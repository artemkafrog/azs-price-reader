import numpy as np
from azs_prices import geometry as G


def test_crop_margin_and_resize_roundtrip():
    img = np.zeros((1000, 2000, 3), np.uint8)
    box = (400, 300, 800, 500)                       # 400x200
    crop, ox, oy = G.crop_with_margin(img, box, 0.10)
    assert (ox, oy) == (360, 280) and crop.shape[:2] == (240, 480)
    small, scale = G.resize_long_side(crop, 640)
    assert max(small.shape[:2]) == 640 and abs(scale - 640 / 480) < 1e-9
    # рамка цены в координатах small -> исходный кадр
    px = (100, 60, 300, 140)
    back = G.remap_box(px, ox, oy, scale)
    assert np.allclose(back, (360 + 75, 280 + 45, 360 + 225, 280 + 105))


def test_crop_margin_clipped_at_border():
    img = np.zeros((100, 100, 3), np.uint8)
    crop, ox, oy = G.crop_with_margin(img, (0, 0, 50, 50), 0.2)
    assert (ox, oy) == (0, 0) and crop.shape[:2] == (60, 60)


def test_crop_price_min_size_and_pad():
    img = np.zeros((200, 400, 3), np.uint8)
    assert G.crop_price(img, (10, 10, 20, 20)) is None            # меньше 24x14
    c = G.crop_price(img, (100, 50, 200, 100), pad=0.04)           # w=100,h=50 -> px=4,py=2
    assert c.shape[:2] == (54, 108)


def test_center_inside_and_dedupe():
    assert G.center_inside((10, 10, 20, 20), (0, 0, 100, 100))
    assert not G.center_inside((110, 10, 120, 20), (0, 0, 100, 100))

    class D:
        def __init__(self, box, conf): self.box, self.conf = box, conf
    keep = G.dedupe([D((0, 0, 10, 10), .5), D((0, 0, 10, 10.5), .9), D((50, 50, 60, 60), .4)])
    assert len(keep) == 2 and keep[0].conf == .9


def test_zip_unpacked_archive_is_aligned_and_complete(tmp_path):
    import zipfile
    from azs_prices.ocr import zip_unpacked_torch_archive
    root = tmp_path / "best"
    (root / "data").mkdir(parents=True); (root / ".data").mkdir()
    (root / "data.pkl").write_bytes(b"P" * 100)
    (root / "version").write_bytes(b"3\n"); (root / "byteorder").write_bytes(b"little")
    (root / ".storage_alignment").write_bytes(b"64"); (root / ".format_version").write_bytes(b"1")
    (root / "data" / "0").write_bytes(b"x" * 1000); (root / ".data" / "serialization_id").write_bytes(b"id")
    out = zip_unpacked_torch_archive(root, tmp_path / "best.pt")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert names[0] == "best/data.pkl" and "best/data/0" in names and "best/.data/serialization_id" in names
        assert z.read("best/data/0") == b"x" * 1000
        raw = out.read_bytes()
        for zi in z.infolist():
            data_start = zi.header_offset + 30 + len(zi.filename.encode()) + int.from_bytes(raw[zi.header_offset + 28:zi.header_offset + 30], "little")
            assert data_start % 64 == 0, zi.filename
