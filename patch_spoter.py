"""
patch_spoter.py
Patches the original SPOTER code (written for PyTorch 1.8 and 64-100 classes) so that it runs with
recent PyTorch and the 184 classes of TSL-ONE-S. Run once inside the spoter/ folder.

    cd spoter && python ../patch_spoter.py

Changes:
 1) spoter/spoter_model.py : the decoder layer accepts the new PyTorch 2.x arguments (tgt_is_causal, ...)
 2) spoter/utils.py        : the per-class statistics table has only 101 entries -> KeyError with 184 classes
 3) train.py               : torch.load in PyTorch >= 2.6 needs weights_only=False
"""
import pathlib

PATCHES = [
    # PyTorch 2.x reads layers[0].self_attn.batch_first -> add a small placeholder (no parameters, same parameter count)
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
    # original bug: checkpoint_index is incremented from epoch 0, so the last checkpoint group is never tested
    ("train.py",
     "        for i in range(checkpoint_index):\n",
     "        for i in range(checkpoint_index + 1):\n"),
    # skip checkpoints that were not saved (e.g. 10 epochs without improvement) instead of raising an error
    ("train.py",
     '                # tested_model = VisionTransformer(dim=2, mlp_dim=108, num_classes=100, depth=12, heads=8)\n',
     '                if not os.path.exists("out-checkpoints/" + args.experiment_name + "/checkpoint_" + checkpoint_id + "_" + str(i) + ".pth"):\n'
     '                    continue\n'),
]

for path, old, new in PATCHES:
    f = pathlib.Path(path)
    s = f.read_text(encoding="utf-8")
    if new in s:
        print(f"[skip] {path} already patched")
    elif old in s:
        f.write_text(s.replace(old, new), encoding="utf-8")
        print(f"[patched] {path}")
    else:
        print(f"[not found] {path} - the code may have changed, check manually")
