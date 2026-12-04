"""
patch_spoter.py
แก้โค้ด SPOTER ต้นฉบับ (เขียนไว้สำหรับ PyTorch 1.8 / 64-100 คลาส) ให้รันได้กับ
PyTorch รุ่นใหม่และ TSL-ONE-S 184 คลาส  รันครั้งเดียวในโฟลเดอร์ spoter/

    cd spoter && python ../patch_spoter.py

จุดที่แก้:
 1) spoter/spoter_model.py : decoder layer รับ argument ใหม่ของ PyTorch 2.x (tgt_is_causal ฯลฯ)
 2) spoter/utils.py        : ตารางสถิติรายคลาสกำหนดไว้แค่ 101 คลาส -> 184 คลาสจะ KeyError
 3) train.py               : torch.load ของ PyTorch >= 2.6 ต้องใส่ weights_only=False
"""
import pathlib

PATCHES = [
    # PyTorch 2.x อ่าน layers[0].self_attn.batch_first -> ใส่ตัวแทนเล็ก ๆ ไว้ (ไม่มีพารามิเตอร์ จำนวนพารามิเตอร์เท่าเดิม)
    ("spoter/spoter_model.py",
     "        del self.self_attn\n",
     "        del self.self_attn\n        self.self_attn = __import__('types').SimpleNamespace(batch_first=False)\n"),
    ("spoter/spoter_model.py",
     "memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:",
     "memory_key_padding_mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:"),
    ("spoter/utils.py",
     "stats = {i: [0, 0] for i in range(101)}",
     "stats = {i: [0, 0] for i in range(1000)}"),
    ("train.py",
     '+ checkpoint_id + "_" + str(i) + ".pth")',
     '+ checkpoint_id + "_" + str(i) + ".pth", weights_only=False)'),
    # บั๊กต้นฉบับ: checkpoint_index เพิ่มตั้งแต่ epoch 0 ทำให้ไม่ได้ทดสอบ checkpoint กลุ่มสุดท้าย
    ("train.py",
     "        for i in range(checkpoint_index):\n",
     "        for i in range(checkpoint_index + 1):\n"),
    # ข้าม checkpoint ที่ไม่ได้ถูกบันทึก (เช่นช่วง 10 epoch ที่ accuracy ไม่ขึ้นเลย) แทนที่จะ error
    ("train.py",
     '                # tested_model = VisionTransformer(dim=2, mlp_dim=108, num_classes=100, depth=12, heads=8)\n',
     '                if not os.path.exists("out-checkpoints/" + args.experiment_name + "/checkpoint_" + checkpoint_id + "_" + str(i) + ".pth"):\n'
     '                    continue\n'),
]

for path, old, new in PATCHES:
    f = pathlib.Path(path)
    s = f.read_text(encoding="utf-8")
    if new in s:
        print(f"[ข้าม] {path} แก้ไปแล้ว")
    elif old in s:
        f.write_text(s.replace(old, new), encoding="utf-8")
        print(f"[แก้แล้ว] {path}")
    else:
        print(f"[ไม่พบ] {path} - โค้ดอาจเปลี่ยนไป ตรวจสอบเอง")
