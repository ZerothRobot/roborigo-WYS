"""把 Roborigo URDF 转换为 Isaac Lab 可用的 USD。

用法：
    python scripts/convert_roborigo_urdf.py
"""

import os

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

ASSET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "fpm", "assets", "data", "Roborigo"))


def main():
    cfg = UrdfConverterCfg(
        asset_path=os.path.join(ASSET_DIR, "urdf", "Roborigo_v2_1.urdf"),
        usd_dir=ASSET_DIR,
        usd_file_name="roborigo.usd",
        force_usd_conversion=True,
        make_instanceable=True,
        fix_base=False,
        merge_fixed_joints=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    )
    converter = UrdfConverter(cfg)
    print(f"[INFO] USD written to {converter.usd_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
