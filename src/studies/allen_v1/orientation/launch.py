"""Run an orientation experiment from a portable JSON configuration."""
import argparse
import json
import os
from enactome.paths import resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/orientation_train.json")
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    values = json.loads(resolve_path(args.config).read_text())
    if args.gpu is not None:
        values["gpu"] = args.gpu
    if values.get("gpu") not in (None, "", "all"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(values["gpu"])
    cache = resolve_path(values["processed_cache"])
    if not cache.is_file():
        from .prepare import prepare
        generated = prepare()
        if generated.resolve() != cache.resolve():
            raise FileNotFoundError(f"Custom orientation cache is missing: {cache}")
    from enactome.studies.allen_v1.orientation import train
    options = train.parse_args([])
    vars(options).update(values)
    for name in (
        "model_config", "processed_cache", "out_root", "local_cache_copy_dir",
        "reuse_train_input_dir", "reuse_eval_input_dir",
        "reuse_train_spike_index_cache_dir", "reuse_eval_spike_index_cache_dir",
        "init_checkpoint", "init_organization_state",
    ):
        value = getattr(options, name, None)
        if value:
            setattr(options, name, resolve_path(value))
    if args.output_root:
        options.out_root = resolve_path(args.output_root)
    if args.run_name:
        options.run_name = args.run_name
    train.main(options)


if __name__ == "__main__":
    main()
