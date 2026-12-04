#!/usr/bin/env python3
"""Run real private ResNet18 inference and shared 1:N face search.

Prepare assets with prepare_face_demo.py first. Use --serve for the local web
demo, --query a/b for a measured command-line run, or --checks for search tests.
    cmake --build build --target face_search_demo -j8
    python3 Test/prepare_face_demo.py
    python3 Test/run_face_demo.py --serve
Both parties run as separate local processes; deployment on independent hosts
provides the non-collusion boundary assumed by the two-party protocols.
"""

import argparse
import asyncio
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import unquote, urlsplit

from run_face_resnet import start_wan_proxy


MIB = 1 << 20


async def run(args, on_phase=lambda phase: None):
    manifest = {} if args.checks else json.loads((args.assets / "public/manifest.json").read_text())
    directory = args.assets / "runs" / f"{time.time_ns()}-{args.query}-{secrets.token_hex(3)}"
    directory.mkdir(parents=True, mode=0o700)
    processes = []
    started = time.perf_counter()
    on_phase("setup")

    async def party(role, port, name):
        command = [str(args.binary), f"r={role}", f"p={port}",
                   f"dir={args.assets / name}", f"he_threads={args.he_threads}",
                   f"checks={int(args.checks)}"]
        if not args.checks:
            command.append(f"threshold={manifest['threshold']:.17g}")
            if role == 2:
                command.append(f"query={args.assets / 'client' / f'query-{args.query}.bin'}")
        with (directory / f"{name}.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=directory, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            processes.append(process)
            async for line in process.stdout:
                message = line.decode(errors="replace")
                log.write(message)
                log.flush()
                if role == 2 and "Private CNN started" in message:
                    on_phase("cnn")
                if role == 2 and "Private search started" in message:
                    on_phase("search")
            status = await process.wait()
            if status:
                raise RuntimeError(f"{name} exited with {status}; see {directory / (name + '.log')}")

    listeners = []
    try:
        async with asyncio.timeout(args.timeout):
            async with asyncio.TaskGroup() as proxy_tasks:
                if args.wan:
                    listeners = await start_wan_proxy(
                        args.port, args.port + 10, args.mbps, args.rtt_ms, args.timeout, proxy_tasks)
                try:
                    async with asyncio.TaskGroup() as parties:
                        parties.create_task(party(1, args.port, "server"))
                        parties.create_task(party(2, args.port + 10 if args.wan else args.port, "client"))
                finally:
                    for listener in listeners:
                        listener.close()
    finally:
        for process in processes:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
        await asyncio.gather(*(process.wait() for process in processes))
        await asyncio.gather(*(listener.wait_closed() for listener in listeners))
    logs = [(directory / f"{role}.log").read_text() for role in ("server", "client")]
    if args.checks:
        if not all("Search checks passed" in log for log in logs):
            raise RuntimeError("Missing search test completion")
        result = {"checks_passed": True, "cold_wall_seconds": time.perf_counter() - started}
    else:
        def numbers(label, cast=float):
            values = [re.search(rf"^{re.escape(label)}: (\S+)$", log, re.MULTILINE) for log in logs]
            if not all(values):
                raise ValueError(f"Missing metric {label!r}")
            return [cast(value[1]) for value in values]

        match = re.search(r"^Result row plus one: (\d+)$", logs[1], re.MULTILINE)
        best_match = re.search(r"^Best candidate row plus one: (\d+)$", logs[1], re.MULTILINE)
        scores_match = re.search(r"^Cosine scores in thousandths: (.+)$", logs[1], re.MULTILINE)
        private_labels = ("Result row plus one:", "Best candidate row plus one:", "Cosine scores in thousandths:")
        if match is None or best_match is None or scores_match is None or any(label in logs[0] for label in private_labels):
            raise RuntimeError("Identities and score results must be returned only to the client")
        row_plus_one = int(match[1])
        best_row = int(best_match[1])
        score_units = [int(value) for value in scores_match[1].split()]
        if (row_plus_one > len(manifest["gallery"]) or not 1 <= best_row <= len(manifest["gallery"])
                or len(score_units) != len(manifest["gallery"]) or any(abs(value) > 1000 for value in score_units)):
            raise RuntimeError("Out-of-range private result")
        if score_units[best_row - 1] != max(score_units) or row_plus_one not in (0, best_row):
            raise RuntimeError("Private maximum and returned results disagree")
        result = {
            "query": args.query,
            "row_plus_one": row_plus_one,
            "identity": manifest["gallery"][row_plus_one - 1]["name"] if row_plus_one else None,
            "best_row_plus_one": best_row,
            "best_identity": manifest["gallery"][best_row - 1]["name"],
            "similarity": score_units[best_row - 1] / 1000,
            "similarity_resolution": 0.001,
            "threshold": manifest["threshold"],
            "scores": [{"row_plus_one": row + 1, "identity": person["name"], "similarity": value / 1000}
                       for row, (person, value) in enumerate(zip(manifest["gallery"], score_units))],
            "score_disclosure": "All gallery scores and the selected maximum, to the client only",
            "cnn_seconds": max(numbers("CNN seconds")),
            "search_seconds": max(numbers("Search seconds")),
            "end_to_end_seconds": max(numbers("End-to-end seconds")),
            "cold_wall_seconds": time.perf_counter() - started,
            "online_mib": sum(numbers("Online bytes sent", int)) / MIB,
            "search_online_mib": sum(numbers("Search online bytes sent", int)) / MIB,
            "ot_refill_mib": sum(numbers("OT refill bytes sent", int)) / MIB,
            "setup_mib": sum(numbers("Setup bytes sent", int)) / MIB,
            "ot_setup_mib": sum(numbers("OT setup bytes sent", int)) / MIB,
            "setup_seconds": max(numbers("Session setup seconds")),
            "packing_seconds": max(numbers("Local packing seconds")),
            "he_threads": args.he_threads,
            "network": {"mbps_per_direction": args.mbps, "rtt_ms": args.rtt_ms} if args.wan else "loopback",
            "protocol": "OptiEncode + M&M + Ferret VOLE",
        }
    result["logs"] = str(directory)
    (directory / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    on_phase("done")
    return result


def serve(args):
    manifest = json.loads((args.assets / "public/manifest.json").read_text())
    state = {"running": False, "phase": "ready", "result": None, "error": None}
    lock = threading.Lock()

    def worker(query):
        task_args = argparse.Namespace(**vars(args))
        task_args.query = query

        def phase(value):
            with lock:
                state["phase"] = value

        try:
            result = asyncio.run(run(task_args, phase))
            with lock:
                state["result"] = result
        except Exception as error:
            print(f"Demo failed: {error}", flush=True)
            with lock:
                state.update(phase="error", error="隐私计算失败，请查看服务终端的运行日志。")
        finally:
            with lock:
                state["running"] = False

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = unquote(urlsplit(self.path).path)
            if route == "/":
                return self.reply(200, Path(__file__).with_name("face_demo.html").read_bytes(), "text/html; charset=utf-8")
            if route == "/api/manifest":
                return self.reply(200, manifest)
            if route == "/api/job":
                with lock:
                    snapshot = dict(state)
                return self.reply(200, snapshot)
            if route.startswith("/public/"):
                public = (args.assets / "public").resolve()
                path = (public / route.removeprefix("/public/")).resolve()
                if path.is_relative_to(public) and path.is_file():
                    return self.reply(200, path.read_bytes(), mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.reply(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/run":
                return self.reply(404, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("Invalid body length")
                query = json.loads(self.rfile.read(length))["query"]
                if query not in {q["id"] for q in manifest["queries"]}:
                    raise ValueError("Unknown query")
            except (ValueError, KeyError, TypeError):
                return self.reply(400, {"error": "Invalid query"})
            with lock:
                if state["running"]:
                    return self.reply(409, {"error": "A query is already running"})
                state.update(running=True, phase="setup", result=None, error=None)
            threading.Thread(target=worker, args=(query,), daemon=True).start()
            self.reply(202, {"started": True})

        def log_message(self, format, *values):
            pass

    print(f"Face demo: http://{args.host}:{args.http_port}", flush=True)
    ThreadingHTTPServer((args.host, args.http_port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("/tmp/sec-ppdl-face-demo"))
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "build/Test/face_search_demo")
    parser.add_argument("--query", choices=("a", "b"), default="a")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=8787)
    parser.add_argument("--he-threads", type=int, default=16)
    parser.add_argument("--port", type=int, default=32500)
    parser.add_argument("--wan", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mbps", type=float, default=400)
    parser.add_argument("--rtt-ms", type=float, default=20)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    args.binary, args.assets = args.binary.resolve(), args.assets.resolve()
    if not args.binary.is_file():
        parser.error(f"Executable not found: {args.binary}")
    if (not 1 <= args.port <= 65512 or args.he_threads < 1 or args.mbps <= 0 or args.rtt_ms < 0
            or args.timeout <= 0 or not all(map(math.isfinite, (args.mbps, args.rtt_ms, args.timeout)))):
        parser.error("Invalid port, thread count, bandwidth, RTT or timeout")
    if args.serve and args.checks:
        parser.error("Use --checks separately from --serve")
    if args.serve:
        serve(args)
    else:
        print(json.dumps(asyncio.run(run(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
