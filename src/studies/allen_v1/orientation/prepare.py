"""Construct the orientation patch directly from the Allen SONATA network."""
import shutil
from enactome.paths import PACKAGE_ROOT, OUTPUTS, EXPERIMENT_DATA
from .patch import build_spatial_patch_processed_cache


def prepare():
    source = build_spatial_patch_processed_cache(
        model_config_path=PACKAGE_ROOT / "configs/allen.json",
        cache_dir=OUTPUTS / "model_cache", network_sample_size=65536,
        network_sample_seed=20260725, center_x_um=0., center_z_um=0.,
        patch_radius_um=0., dt_ms=1., rebuild=False,
    )
    target = EXPERIMENT_DATA / "orientation/initial_reference/processed_patch.pkl"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return target


if __name__ == "__main__":
    print(prepare())
