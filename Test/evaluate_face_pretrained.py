#!/usr/bin/env python3
"""Evaluate frozen classification features before building the private face demo.

Requires torch, torchvision, scikit-learn and numpy. Run from the repository root:
    python3 Test/evaluate_face_pretrained.py --work-dir /tmp/face-pretrained
    python3 Test/evaluate_face_pretrained.py --backbones 20 32 --cifar-classes 100 --pool-grid 8

This is a plaintext feasibility experiment, not a private inference benchmark.
Downloads are cached outside the repository. No face training is performed.
Pooling and centering alternatives are exploratory comparisons on the same
small dataset, not an independent estimate of general face recognition accuracy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.datasets import fetch_olivetti_faces
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34
from torchvision.models.resnet import BasicBlock


CIFAR_URLS = {
    (10, 20): "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt",
    (10, 32): "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet32-ef93fc4d.pt",
    (100, 20): "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar100_resnet20-23dac2f1.pt",
    (100, 32): "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar100_resnet32-84213ce6.pt",
}
GALLERY_IDS = np.arange(10, 30)
CALIBRATION_UNKNOWN_IDS = np.arange(10)
TEST_UNKNOWN_IDS = np.arange(30, 40)
CALIBRATION_PHOTOS = np.arange(3, 6)
TEST_PHOTOS = np.arange(6, 10)


class CifarResNet(nn.Module):
    """The projection-shortcut CIFAR topology used by FaceResNet64."""

    def __init__(self, depth, classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        incoming = 16
        for stage, outgoing in enumerate((16, 32, 64), 1):
            blocks = []
            for block in range((depth - 2) // 6):
                stride = 2 if stage > 1 and block == 0 else 1
                shortcut = None
                if incoming != outgoing:
                    shortcut = nn.Sequential(
                        nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(outgoing),
                    )
                blocks.append(BasicBlock(incoming, outgoing, stride, shortcut))
                incoming = outgoing
            setattr(self, f"layer{stage}", nn.Sequential(*blocks))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for stage in (self.layer1, self.layer2, self.layer3):
            x = stage(x)
        return self.fc(self.avgpool(x).flatten(1))


def load_model(backbone, cache, cifar_classes=10):
    if backbone in (18, 34):
        factory, weights = {
            18: (resnet18, ResNet18_Weights.IMAGENET1K_V1),
            34: (resnet34, ResNet34_Weights.IMAGENET1K_V1),
        }[backbone]
        model, url = factory(weights=None), weights.url
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        model, url = CifarResNet(backbone, cifar_classes), CIFAR_URLS[cifar_classes, backbone]
        if cifar_classes == 10:
            mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        else:
            mean, std = (0.5070, 0.4865, 0.4409), (0.2673, 0.2564, 0.2761)
    state = torch.hub.load_state_dict_from_url(
        url, model_dir=str(cache), map_location="cpu", progress=False,
        check_hash=True, weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model.fc = nn.Identity()
    model.eval().requires_grad_(False)
    checkpoint = cache / url.rsplit("/", 1)[1]
    return model, mean, std, {
        "url": url,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_data": "ImageNet-1K" if backbone in (18, 34) else f"CIFAR-{cifar_classes}",
        "mean": mean,
        "std": std,
    }


def unit_vectors(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norms <= 0):
        raise ValueError("Nonfinite or zero embeddings")
    return x / norms


def image_indices(identities, photos):
    return (np.asarray(identities)[:, None] * 10 + np.asarray(photos)).ravel()


def scores(features, templates, identities, photos):
    indices = image_indices(identities, photos)
    similarities = features[indices] @ templates.T
    best = similarities.argmax(axis=1)
    return similarities.max(axis=1), GALLERY_IDS[best], indices // 10


def calibrate_threshold(known, unknown):
    values = np.unique(np.concatenate((known[0], unknown[0])))
    candidates = np.concatenate(([-1.0], np.nextafter(values, np.inf)))
    correct = known[1] == known[2]
    # Balance correct identification with rejection. Never use test scores here.
    quality = np.array([
        0.5 * (np.mean(correct & (known[0] >= threshold))
               + np.mean(unknown[0] < threshold))
        for threshold in candidates
    ])
    return float(candidates[np.flatnonzero(quality == quality.max())[-1]])


def retrieval_metrics(known, unknown, threshold):
    accepted = known[0] >= threshold
    correct = known[1] == known[2]
    return {
        "threshold": threshold,
        "known_queries": int(len(accepted)),
        "unknown_queries": int(len(unknown[0])),
        "closed_set_top1": float(correct.mean()),
        "correct_known_accepted": float((accepted & correct).mean()),
        "known_wrong_identity_accepted": float((accepted & ~correct).mean()),
        "known_rejected": float((~accepted).mean()),
        "unknown_false_accept": float((unknown[0] >= threshold).mean()),
        "unknown_rejected": float((unknown[0] < threshold).mean()),
    }


def evaluate(features, gallery_photos):
    features = unit_vectors(features).astype(np.float64)
    templates = unit_vectors(np.stack([
        features[image_indices([identity], gallery_photos)].mean(axis=0)
        for identity in GALLERY_IDS
    ]))
    cal_known = scores(features, templates, GALLERY_IDS, CALIBRATION_PHOTOS)
    cal_unknown = scores(features, templates, CALIBRATION_UNKNOWN_IDS, CALIBRATION_PHOTOS)
    test_known = scores(features, templates, GALLERY_IDS, TEST_PHOTOS)
    test_unknown = scores(features, templates, TEST_UNKNOWN_IDS, TEST_PHOTOS)
    threshold = calibrate_threshold(cal_known, cal_unknown)
    # An alternative threshold with no false accepts on the calibration split.
    strict_threshold = float(np.nextafter(cal_unknown[0].max(), np.inf))
    return {
        "gallery_photos": list(map(int, gallery_photos)),
        "calibration": retrieval_metrics(cal_known, cal_unknown, threshold),
        "test": retrieval_metrics(test_known, test_unknown, threshold),
        "test_at_zero_calibration_false_accept": retrieval_metrics(
            test_known, test_unknown, strict_threshold),
        "queries": [
            {"image_index": int(index), "identity": int(identity),
             "predicted_identity": int(prediction), "score": float(score),
             "accepted": bool(score >= threshold)}
            for identities in (GALLERY_IDS, TEST_UNKNOWN_IDS)
            for (score, prediction, identity), index in zip(
                zip(*scores(features, templates, identities, TEST_PHOTOS)),
                image_indices(identities, TEST_PHOTOS))
        ],
    }


def extract_features(model, images, mean, std, batch_size):
    mean = torch.tensor(mean).reshape(1, 3, 1, 1)
    std = torch.tensor(std).reshape(1, 3, 1, 1)
    outputs = []
    with torch.inference_mode():
        # Warm up independently of the recorded plaintext inference time.
        model((torch.from_numpy(images[:1, None]).repeat(1, 3, 1, 1) - mean) / std)
        single_seconds = []
        for index in (106, 196, 306):
            x = torch.from_numpy(images[index:index + 1, None]).repeat(1, 3, 1, 1)
            start = time.perf_counter()
            model((x - mean) / std)
            single_seconds.append(time.perf_counter() - start)
        start = time.perf_counter()
        for offset in range(0, len(images), batch_size):
            x = torch.from_numpy(images[offset:offset + batch_size, None]).repeat(1, 3, 1, 1)
            outputs.append(model((x - mean) / std).numpy())
    return np.concatenate(outputs), time.perf_counter() - start, single_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", type=int, choices=(18, 20, 32, 34),
                        default=(18, 20, 32, 34))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/sec-ppdl-face-pretrained"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--feature-modes", nargs="+", choices=("raw", "public-centered"),
                        default=("raw", "public-centered"))
    parser.add_argument("--pool-grid", type=int, choices=(1, 2, 4, 8), default=1,
                        help="Retain a spatial grid instead of a single global average")
    parser.add_argument("--cifar-classes", type=int, choices=(10, 100), default=10)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch-size must be positive")
    if args.pool_grid > 2 and any(n in (18, 34) for n in args.backbones):
        parser.error("ResNet18/34 have only a 2x2 final map at input size 64")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.cifar_classes == 10 else "-cifar100"
    suffix += "" if args.pool_grid == 1 else f"-pool{args.pool_grid}"
    result_path = args.work_dir / f"summary{suffix}.json"
    data = fetch_olivetti_faces(data_home=str(args.work_dir / "data"), shuffle=False)
    np.testing.assert_array_equal(data.target, np.repeat(np.arange(40), 10))
    report = {
        "experiment": "plaintext frozen classification backbone features; no face training",
        "private_inference": False,
        "dataset": "Olivetti faces (40 people, 10 real grayscale photographs each)",
        "dataset_source": "https://scikit-learn.org/stable/datasets/real_world.html#the-olivetti-faces-dataset",
        "input": "64x64 grayscale repeated in three RGB channels; pretrained normalization",
        "gallery_ids": GALLERY_IDS.tolist(),
        "calibration_unknown_ids": CALIBRATION_UNKNOWN_IDS.tolist(),
        "test_unknown_ids": TEST_UNKNOWN_IDS.tolist(),
        "calibration_photos": CALIBRATION_PHOTOS.tolist(),
        "test_photos": TEST_PHOTOS.tolist(),
        "template": "L2-normalize each photo feature, average per identity, L2-normalize the average",
        "score": "cosine similarity; argmax over 20 enrolled identities, then threshold",
        "public_centering": {
            "identities": CALIBRATION_UNKNOWN_IDS.tolist(),
            "photos": [0, 1, 2],
            "operation": "subtract the unlabeled mean of 30 public calibration photo features before L2 normalization",
            "note": "Exploratory alternative; the raw results remain reported. No test photos or enrolled identities are used to compute this mean.",
        },
        "threads": args.threads,
        "pool_grid": args.pool_grid,
        "batch_size": args.batch_size,
        "torch": torch.__version__,
        "models": {},
    }
    for backbone in args.backbones:
        print(f"Loading ResNet{backbone}", flush=True)
        model, mean, std, source = load_model(backbone, args.work_dir / "weights", args.cifar_classes)
        model.avgpool = nn.AdaptiveAvgPool2d((args.pool_grid, args.pool_grid))
        features, seconds, single_seconds = extract_features(
            model, data.images, mean, std, args.batch_size)
        center = features[image_indices(CALIBRATION_UNKNOWN_IDS, np.arange(3))].mean(axis=0)
        np.savez_compressed(args.work_dir / f"resnet{backbone}{suffix}-features.npz",
                            features=features, labels=data.target, public_center=center)
        report["models"][str(backbone)] = {
            "weights": source,
            "embedding_dimension": int(features.shape[1]),
            "plaintext_feature_seconds_400_images": seconds,
            "plaintext_seconds_per_image_batched": seconds / len(data.images),
            "plaintext_single_image_seconds": single_seconds,
            "feature_modes": {},
        }
        for mode in args.feature_modes:
            transformed = features if mode == "raw" else features - center
            runs = {str(count): evaluate(transformed, np.arange(count)) for count in (1, 3)}
            rotations = [evaluate(transformed, [photo])["test"]["closed_set_top1"]
                         for photo in range(3)]
            report["models"][str(backbone)]["feature_modes"][mode] = {
                "single_gallery_photo_top1_for_photos_0_1_2": rotations,
                "runs": runs,
            }
            for count, run in runs.items():
                test = run["test"]
                print(f"ResNet{backbone}, grid={args.pool_grid}, mode={mode}, gallery photos/person={count}: "
                      f"top1={test['closed_set_top1']:.1%}, "
                      f"correct accepted={test['correct_known_accepted']:.1%}, "
                      f"unknown false accept={test['unknown_false_accept']:.1%}, "
                      f"threshold={test['threshold']:.6f}", flush=True)
        result_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results: {result_path}", flush=True)


if __name__ == "__main__":
    main()
