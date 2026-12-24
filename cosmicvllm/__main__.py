from __future__ import annotations

import argparse
import json
import os
import sys
import uvicorn

from .api import create_app
from .benchmarks import BenchmarkSuiteRunner, DEFAULT_BENCHMARK_PROMPTS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cosmicvllm", description="Cosmic Factory Local Multi-Engine Runtime Server")
    sub = parser.add_subparsers(dest="cmd")

    serve = sub.add_parser("serve", help="Run the Cosmic Factory API & UI gateway")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=1234)

    bench = sub.add_parser("benchmark", help="Run comparative multi-engine inference benchmarks")
    bench.add_argument("--model-id", required=True, help="Library model ID, name, or local path")
    bench.add_argument("--engines", default="cosmic_turbo,cosmic_compress,standard,vllm", help="Comma-separated engine IDs")
    bench.add_argument("--gpu-ids", default=None, help="Comma-separated GPU indices, e.g. 0,1")
    bench.add_argument("--context-length", type=int, default=8192)
    bench.add_argument("--max-tokens", type=int, default=256)
    bench.add_argument("--warmup", type=int, default=1)
    bench.add_argument("--prompts", type=int, default=len(DEFAULT_BENCHMARK_PROMPTS), help="Number of deterministic prompts (>=3)")
    bench.add_argument("--lmstudio-baseline-json", default=None, help="Optional JSON file with external baseline telemetry")
    bench.add_argument("--output", default=None, help="Optional output JSON path")
    bench.add_argument("--debranded", action="store_true", help="Emit customer-facing de-branded summary")

    args = parser.parse_args(argv)

    if getattr(args, "cmd", None) == "benchmark":
        engines = [e.strip() for e in str(args.engines).split(",") if e.strip()]
        prompt_count = max(3, int(args.prompts))
        base_prompts = list(DEFAULT_BENCHMARK_PROMPTS)
        prompts = [base_prompts[i % len(base_prompts)] for i in range(prompt_count)]
        runner = BenchmarkSuiteRunner()
        report = runner.run_suite(
            args.model_id,
            engines=engines,
            gpu_ids=args.gpu_ids,
            context_length=args.context_length,
            max_tokens=args.max_tokens,
            warmup_runs=args.warmup,
            prompts=prompts,
            lmstudio_baseline_json=args.lmstudio_baseline_json,
            debranded=bool(args.debranded),
            output_path=args.output,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 1234)
    app = create_app(gateway_port=port, gateway_host=host)
    access_log = os.environ.get("COSMICVLLM_ACCESS_LOG", "0").strip().lower() in ("1", "true", "yes")
    uvicorn.run(app, host=host, port=port, log_level="info", access_log=access_log)


if __name__ == "__main__":
    main(sys.argv[1:])
