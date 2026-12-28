import base64
from io import BytesIO
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image

from roboicl.policy import observation_images as images
from twin_demo import ORDER, fk, rot


def test_twin_native_panels_are_scoped_and_in_order():
    assert images.image_layout_metadata("triptych")["size_wh"] == [1920, 480]
    tag = images.panel_size.set((320, 240))
    try:
        tiles = {}
        for i, name in enumerate(ORDER):
            array = np.zeros((240, 320, 3), dtype=np.uint8)
            array[:, :, i] = 250
            tiles[name] = images.encode_camera_rgb(array, "native_jpeg")
        part, = images.camera_input_parts(0, tiles, ORDER, profile="native_jpeg",
                                           detail="original", image_layout="triptych")
        raw = base64.b64decode(part["image_url"].split(",")[1])
        rgb = np.asarray(Image.open(BytesIO(raw)))
        assert rgb.shape == (240, 960, 3)
        assert list(rgb[100, [160, 480, 800]].argmax(axis=1)) == [0, 1, 2]
        assert "960x240" in images.image_layout_content("triptych")[0]["text"]
    finally:
        images.panel_size.reset(tag)
    assert images.image_layout_metadata("triptych")["size_wh"] == [1920, 480]


def test_twin_fk_link_frame_and_wxyz():
    urdf = ET.fromstring("""<robot>
        <joint name="j" type="revolute">
            <child link="hand"/><parent link="root"/>
            <origin xyz="1 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
        </joint></robot>""")
    cfg = dict(arm_joints_name=[["j"]], move_group=["hand"],
               robot_pose=[[0,1,0,1,0,0,0]], delta_matrix=np.eye(3),
               global_trans_matrix=np.diag([1,-1,-1]), gripper_bias=.12)
    pose = fk(urdf, cfg, "left", np.array([[np.pi/2]]))[0]
    assert np.allclose(pose[:3], [1,1,0])
    assert np.allclose(rot(pose[3:]).apply([1,0,0]), [0,1,0])
    assert np.allclose(rot(pose[3:]).apply([0,0,1]), [0,0,1])


def test_twin_gripper_marks_slow_open_and_close():
    from twin_demo import gripper_events

    closed = np.linspace(1, 0, 15)
    assert abs(np.diff(closed)).max() < .1
    targets = np.r_[1, closed, 0, closed[::-1]]
    assert gripper_events(targets) == [1, 7, 14, 17, 23, 30]


def test_twin_gripper_deduplicates_short_moves_and_ignores_jitter():
    from twin_demo import gripper_events

    assert gripper_events([1, 1, 0, 0, 1]) == [1, 3]
    assert gripper_events([1, .98, .96, .98, .96, .99]) == []
    assert gripper_events([1, .95, .9, .9]) == [0, 1]
    assert gripper_events([0] * 140) == []


def test_twin10_caption_uses_train_language_and_has_fallback():
    import pytest
    from twin_demo import training_caption

    captions = ["Use the left arm", "Pick the bottle", "Turn it upright"]
    assert training_caption("move_pillbottle_pad", captions) == captions[1]
    assert training_caption("adjust_bottle", captions) == captions[2]
    assert training_caption("handover_block", captions[:1]) == captions[0]
    with pytest.raises(ValueError):
        training_caption("click_bell", ["", "Press {object}"])


def test_twin10_distinct_pinned_tasks():
    import json
    from pathlib import Path

    spec = json.loads((Path(__file__).parents[1] / "configs/twin10.json").read_text())
    assert spec["episode"] == 0 and len(spec["tasks"]) == 10
    assert "adjust_bottle" not in spec["tasks"]
    assert {k: v["episode"] for k, v in spec["tasks"].items() if "episode" in v} == {"turn_switch": 1}
    assert len({t["oid"] for t in spec["tasks"].values()}) == 10
    for task, src in spec["tasks"].items():
        assert task.isidentifier() and src["size"] > 0 and len(bytes.fromhex(src["oid"])) == 32


def test_twin50_first_valid_train_is_atomic(tmp_path, monkeypatch):
    import twin_demo
    from pathlib import Path
    import json

    spec = json.loads((Path(__file__).parents[1] / "configs/twin50.json").read_text())
    assert len(spec["tasks"]) == 50
    assert len({src["oid"] for src in spec["tasks"].values()}) == 50
    tried = []

    def fixture(root, demo, folder, task, episode):
        tried.append(episode)
        folder.mkdir()
        (folder / f"episode{episode}").touch()
        if episode == 0:
            raise ValueError("Need valid start and terminal anchors")

    monkeypatch.setattr(twin_demo, "prepare", fixture)
    out = tmp_path / "pack"
    assert twin_demo.prepare_first_valid(None, None, out, "turn_switch") == 1
    assert tried == [0, 1]
    assert list(out.iterdir()) == [out / "episode1"]
