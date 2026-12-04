#!/usr/bin/env python3
"""Prepare public photos, server weights and two private gallery shares.

The gallery owner runs plaintext enrollment on its own photographs, normalizes
the resulting templates, and shares them using OS randomness. Query features
are never included in the runtime bundle: the private executable computes them.
Requires the same Python dependencies as evaluate_face_pretrained.py.
"""

import argparse
import copy
import json
from pathlib import Path
import secrets
import struct

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_olivetti_faces
import torch
from torch import nn

from evaluate_face_pretrained import (
    CALIBRATION_PHOTOS, CALIBRATION_UNKNOWN_IDS, GALLERY_IDS,
    calibrate_threshold, extract_features, image_indices, load_model, scores, unit_vectors,
)


MASK = np.uint64((1 << 37) - 1)


def fixed12(x):
    x = np.asarray(x, dtype=np.float64)
    return (np.copysign(np.floor(np.abs(x) * 4096 + 0.5), x)
            .astype(np.int64).astype("<u8") & MASK)


def folded_convolutions(model):
    names = [("conv1", "bn1")]
    for stage in range(1, 5):
        for block, layer in enumerate(getattr(model, f"layer{stage}")):
            prefix = f"layer{stage}.{block}."
            names.extend((prefix + f"conv{i}", prefix + f"bn{i}") for i in (1, 2))
            if layer.downsample is not None:
                names.append((prefix + "downsample.0", prefix + "downsample.1"))
    fused_model = copy.deepcopy(model)
    parameters = []
    for conv_name, bn_name in names:
        conv, bn = model.get_submodule(conv_name), model.get_submodule(bn_name)
        fused = nn.utils.fuse_conv_bn_eval(conv, bn)
        for name, replacement in ((conv_name, fused), (bn_name, nn.Identity())):
            prefix, _, leaf = name.rpartition(".")
            setattr(fused_model.get_submodule(prefix) if prefix else fused_model, leaf, replacement)
        parameters.append((fused.weight.detach().numpy(), fused.bias.detach().numpy()))
    return fused_model, parameters


def write_bundle(path, magic, shape, values):
    with path.open("wb") as file:
        file.write(magic)
        file.write(struct.pack("<" + "I" * len(shape), *shape))
        file.write(np.asarray(values, dtype="<u8").tobytes())
    path.chmod(0o600)


def prepare(args):
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    root = args.output_dir.resolve()
    for directory in (root, root / "server", root / "client", root / "public" / "images"):
        directory.mkdir(parents=True, exist_ok=True)
    (root / "server").chmod(0o700)
    (root / "client").chmod(0o700)
    data = fetch_olivetti_faces(data_home=str(args.cache_dir / "data"), shuffle=False)
    # The displayed PNG and the protocol's input use exactly the same pixels.
    pixels = np.rint(data.images * 255).astype(np.uint8)
    images = pixels.astype(np.float32) / 255
    model, mean, std, source = load_model(18, args.cache_dir / "weights")
    features, _, _ = extract_features(model, images, mean, std, 16)
    fused_model, parameters = folded_convolutions(model)
    fused_features, _, _ = extract_features(fused_model, images, mean, std, 16)
    np.testing.assert_allclose(features, fused_features, rtol=1e-3, atol=2e-4)
    features = unit_vectors(features).astype(np.float64)
    templates = unit_vectors(np.stack([
        features[image_indices([identity], [0, 1, 2])].mean(axis=0)
        for identity in GALLERY_IDS
    ]))
    threshold = calibrate_threshold(
        scores(features, templates, GALLERY_IDS, CALIBRATION_PHOTOS),
        scores(features, templates, CALIBRATION_UNKNOWN_IDS, CALIBRATION_PHOTOS),
    )
    with (root / "server" / "weights.bin").open("wb") as file:
        file.write(b"FRW1" + struct.pack("<I", len(parameters)))
        for weight, bias in parameters:
            file.write(np.asarray(weight, dtype="<f4").tobytes())
            file.write(np.asarray(bias, dtype="<f4").tobytes())
    (root / "server" / "weights.bin").chmod(0o600)
    encoded = fixed12(templates)
    decoded = encoded.astype(np.int64).copy()
    decoded[decoded >= (1 << 36)] -= 1 << 37
    decoded = decoded.astype(np.float64) / 4096
    if np.max((decoded * decoded).sum(axis=1)) > 2:
        raise ValueError("Gallery norm exceeds the private cosine bound")
    mask = np.frombuffer(secrets.token_bytes(encoded.size * 8), dtype="<u8").reshape(encoded.shape) & MASK
    write_bundle(root / "server" / "gallery.bin", b"FRG1", encoded.shape, mask)
    write_bundle(root / "client" / "gallery.bin", b"FRG1", encoded.shape, (encoded - mask) & MASK)
    roster = []
    for identity in GALLERY_IDS:
        photos = []
        for photo in (0, 1, 2):
            filename = f"images/person-{identity + 1}-{photo}.png"
            Image.fromarray(pixels[identity * 10 + photo]).save(root / "public" / filename)
            photos.append(filename)
        roster.append({"name": f"人员 {identity + 1:02d}", "photos": photos})
    queries, references = [], {}
    mean_tensor = np.asarray(mean, dtype=np.float32)[:, None, None]
    std_tensor = np.asarray(std, dtype=np.float32)[:, None, None]
    # This is an illustrative successful example, not an accuracy evaluation.
    # Select a distinct photo of the first enrolled person with a clear margin.
    candidates = image_indices([GALLERY_IDS[0]], [6, 7, 8, 9])
    candidates = [int(i) for i in candidates if (features[i] @ templates.T).argmax() == 0]
    if not candidates:
        raise ValueError("No correctly identified photo of the first enrolled person")
    known_index = max(candidates, key=lambda i: float(features[i] @ templates[0]))
    if float(features[known_index] @ templates[0]) < threshold + 0.01:
        raise ValueError("The illustration needs a wider recognition margin")
    for key, image_index in (("a", known_index), ("b", 306)):
        filename = f"images/query-{key}.png"
        Image.fromarray(pixels[image_index]).save(root / "public" / filename)
        image = (np.repeat(images[image_index][None], 3, axis=0) - mean_tensor) / std_tensor
        write_bundle(root / "client" / f"query-{key}.bin", b"FRI1", [image.size], fixed12(image))
        # Independent plaintext reference is kept outside the web-served tree.
        # It is used for tests only, never as the displayed runtime result.
        similarity = features[image_index] @ templates.T
        row = int(similarity.argmax())
        expected = row + 1 if similarity[row] >= threshold else 0
        if np.max(np.abs(fused_features[image_index])) >= 64:
            raise ValueError("Query exceeds the public /64 feature rescaling bound")
        references[key] = {"image_index": image_index, "true_identity": int(data.target[image_index]),
                           "row_plus_one": expected, "cosine": float(similarity[row])}
        queries.append({"id": key, "name": f"照片 {key.upper()}", "photo": filename})
    if references["a"]["row_plus_one"] != 1 or references["b"]["row_plus_one"] != 0:
        raise ValueError(f"The fixed demo queries did not pass the plaintext reference: {references}, threshold={threshold}")
    manifest = {"backbone": "ResNet18", "input_size": 64, "embedding_dimension": 512,
                "threshold": threshold, "gallery": roster, "queries": queries,
                "enrollment": "Owner computes templates locally, normalizes and secret-shares them",
                "dataset": "Olivetti faces / AT&T Laboratories Cambridge",
                "dataset_url": "https://scikit-learn.org/stable/datasets/real_world.html#the-olivetti-faces-dataset",
                "weights": source, "feature_rescaling": 64}
    (root / "public" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (root / "reference.json").write_text(json.dumps(references, indent=2) + "\n")
    print(f"Prepared 20 identities, 60 enrollment photos and 2 query photos in {root}")
    print(f"FP32 references: {references}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/sec-ppdl-face-pretrained"))
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/sec-ppdl-face-demo"))
    prepare(parser.parse_args())
