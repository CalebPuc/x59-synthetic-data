"""Check your TODO functions with small fake inputs. No GPU, dataset or Stable Diffusion needed.

Usage (from the project folder):
    python -m tests.check_todos          # check all 10
    python -m tests.check_todos 2 8      # check only TODO 2 and TODO 8

Each check prints PASS, FAIL (with the reason) or NOT DONE (still raises NotImplementedError).
Passing means your function behaves correctly on these cases. It is not a full proof.

[Provided scaffolding: generated with Claude (Anthropic); see ATTRIBUTION.md]
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset


def check_1():
    from src.data import build_transforms
    tf = build_transforms(train=True)
    img = Image.fromarray(np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8))
    outs = [tf(img) for _ in range(5)]
    assert outs[0].shape == (3, 224, 224), f"output shape {tuple(outs[0].shape)}, expected (3, 224, 224)"
    assert outs[0].min() < 0, "values never negative: did you forget NORMALIZE at the end?"
    assert any(not torch.equal(outs[0], o) for o in outs[1:]), "output never changes: no random augmentation?"
    names = [type(t).__name__ for t in tf.transforms]
    n_aug = len([n for n in names if n not in ("ToTensor", "Normalize", "Resize", "CenterCrop")])
    assert n_aug >= 4, f"found {n_aug} augmentation transforms ({names}); the rubric item wants 4+"
    assert names[-2:] == ["ToTensor", "Normalize"], "end with ToTensor() then NORMALIZE"


def check_2():
    from src.data import sample_k_shot
    labels = [c for c in range(20) for _ in range(10)]
    classes = [3, 7, 12]
    for k in (1, 5, 10):
        idx = sample_k_shot(labels, classes, k, seed=1)
        got = sorted(labels[i] for i in idx)
        assert got == sorted(classes * k), f"k={k}: wrong classes/counts {got}"
        assert len(set(idx)) == len(idx), "an index was chosen twice"
    a, b = sample_k_shot(labels, classes, 5, 42), sample_k_shot(labels, classes, 5, 42)
    assert a == b, "same seed gave different indices (use random.Random(seed))"
    assert sample_k_shot(labels, classes, 5, 43) != a, "different seeds always give the same result?"
    try:
        sample_k_shot(labels, classes, 11, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("k larger than available images should raise ValueError")


def check_3():
    from src.models import build_model
    model = build_model(10, dropout=0.3, pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 10), f"output shape {tuple(out.shape)}, expected (2, 10)"
    assert any(isinstance(m, nn.Dropout) for m in model.fc.modules()), "no nn.Dropout in model.fc"
    assert all(p.requires_grad for p in model.parameters()), "some parameters are frozen"


def _tiny_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(8, 3))


def check_4():
    from src.evaluate import predict
    model = _tiny_model()
    x = torch.randn(23, 8); y = torch.randint(0, 3, (23,))
    model.train()
    y_true, y_pred = predict(model, DataLoader(TensorDataset(x, y), batch_size=5), "cpu")
    assert isinstance(y_true, np.ndarray) and isinstance(y_pred, np.ndarray), "return numpy arrays"
    assert len(y_true) == len(y_pred) == 23, "should cover every example in the loader"
    assert np.array_equal(y_true, y.numpy()), "y_true doesn't match the labels (order changed?)"
    assert np.array_equal(y_pred, model(x).argmax(1).numpy()), "predictions should be argmax of logits"
    assert not model.training, "model should be in eval mode (model.eval())"


def check_5():
    from src.evaluate import compute_metrics
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 2, 2, 0, 0])
    m = compute_metrics(y_true, y_pred, 3)
    assert abs(m["accuracy"] - 0.7) < 1e-6, f"accuracy {m['accuracy']}, expected 0.7"
    assert np.allclose(m["per_class_recall"], [0.75, 1.0, 0.5]), f"per_class_recall {m['per_class_recall']}"
    assert abs(m["worst_class_recall"] - 0.5) < 1e-6, "worst_class_recall should be the minimum"
    assert abs(m["macro_f1"] - 0.7111111) < 1e-4, f"macro_f1 {m['macro_f1']}, expected about 0.711"
    assert isinstance(m["accuracy"], float) and isinstance(m["per_class_recall"], list), \
        "use plain floats / a list so results save to JSON"


def check_6():
    from src.train_classifier import train_step
    model = _tiny_model()
    x = torch.randn(64, 8); y = (x[:, 0] > 0).long()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    losses = [train_step(model, (x, y), opt, nn.CrossEntropyLoss(), "cpu") for _ in range(30)]
    assert isinstance(losses[0], float), "return loss.item() (a Python float)"
    assert losses[-1] < losses[0] * 0.7, f"loss didn't go down ({losses[0]:.3f} -> {losses[-1]:.3f})"


def check_7():
    from src.train_classifier import EarlyStopper
    model = _tiny_model()
    s = EarlyStopper(patience=2)
    assert s.update(0.5, model) is False
    saved = s.best_state["1.weight"].clone()
    with torch.no_grad():
        model[1].weight.add_(1.0)            # model keeps training after the best point
    assert torch.equal(s.best_state["1.weight"], saved), \
        "best_state changed when the model changed: store a COPY (copy.deepcopy)"
    assert s.update(0.4, model) is False, "1 bad check < patience 2: should not stop yet"
    assert s.update(0.6, model) is False and s.best_acc == 0.6 and s.bad_checks == 0, \
        "an improvement should update best_acc and reset bad_checks"
    assert s.update(0.6, model) is False, "equal accuracy is not an improvement (1 bad check)"
    assert s.update(0.55, model) is True, "2 bad checks in a row = patience reached: should return True"


def check_8():
    from src.train_lora import diffusion_loss
    calls = {}

    class ZeroUNet:                            # pretends to be a UNet that always predicts 0
        def __call__(self, x, t, encoder_hidden_states):
            calls["x"], calls["t"], calls["emb"] = x, t, encoder_hidden_states
            return SimpleNamespace(sample=torch.zeros_like(x, requires_grad=True))

    class Sched:
        config = SimpleNamespace(num_train_timesteps=1000)
        def add_noise(self, latents, noise, t):
            calls["add_noise"] = True
            a = torch.linspace(0.999, 0.01, 1000)[t].view(-1, 1, 1, 1)
            return a.sqrt() * latents + (1 - a).sqrt() * noise

    torch.manual_seed(0)
    latents = torch.randn(8, 4, 64, 64) * 3     # clean latents have std 3, noise has std 1
    emb = torch.randn(8, 77, 768)
    loss = diffusion_loss(ZeroUNet(), Sched(), latents, emb)
    assert loss.dim() == 0, "return a single scalar loss"
    assert loss.requires_grad, "loss must stay connected to the graph"
    assert calls["t"].shape == (8,), f"need one timestep per image, got shape {tuple(calls['t'].shape)}"
    assert calls["t"].dtype == torch.long and 0 <= calls["t"].min() and calls["t"].max() < 1000, \
        "timesteps should be integers in [0, 1000)"
    assert len(set(calls["t"].tolist())) > 1, "timesteps should be random per image"
    assert calls["emb"] is emb, "pass text_emb as encoder_hidden_states"
    assert not torch.equal(calls["x"], latents), "the UNet should get NOISY latents, not clean ones"
    assert 0.9 < loss.item() < 1.1, (f"loss={loss.item():.2f}. With a UNet predicting zeros, the loss "
                                    "should be about 1.0 (the noise variance). If it's about 9, you're "
                                    "comparing against the latents instead of the noise.")


def check_9():
    from src.generate import make_images
    seen = {}

    class FakePipe:
        device = torch.device("cpu")
        def __call__(self, prompt, num_inference_steps, guidance_scale, generator, **kw):
            seen.update(prompt=prompt, steps=num_inference_steps, g=guidance_scale, gens=generator, kw=kw)
            return SimpleNamespace(images=[Image.new("RGB", (8, 8)) for _ in prompt])

    imgs = make_images(FakePipe(), "NASA X-59", start=6, count=3, guidance=7.5, steps=30,
                       extra={"cross_attention_kwargs": {"scale": 0.8}})
    assert len(imgs) == 3, "should return `count` images"
    assert isinstance(seen["prompt"], list) and len(seen["prompt"]) == 3, "pass a list of `count` prompts"
    assert all("NASA X-59" in p for p in seen["prompt"]), "every prompt should contain the name"
    assert len(set(seen["prompt"])) == 3, "prompts should rotate through the templates"
    assert seen["steps"] == 30 and seen["g"] == 7.5, "pass num_inference_steps and guidance_scale"
    assert len(seen["gens"]) == 3, "one generator per image"
    seeds = [g.initial_seed() for g in seen["gens"]]
    assert len(set(seeds)) == 3, "each image needs its own seed"
    assert seen["kw"] == {"cross_attention_kwargs": {"scale": 0.8}}, "pass **extra to the pipeline"
    make_images(FakePipe(), "NASA X-59", start=6, count=3, guidance=7.5, steps=30)
    assert [g.initial_seed() for g in seen["gens"]] == seeds, "same image numbers should give the same seeds"


def check_10():
    from src.clip_filter import select_images
    sims = torch.tensor([
        [0.30, 0.20, 0.10],   # 0: on-class, score .30
        [0.20, 0.35, 0.10],   # 1: CLIP thinks class 1 -> reject
        [0.33, 0.10, 0.10],   # 2: on-class, score .33
        [0.25, 0.10, 0.24],   # 3: on-class, score .25
        [0.28, 0.10, 0.31],   # 4: CLIP thinks class 2 -> reject
        [0.31, 0.30, 0.10],   # 5: on-class, score .31
    ])
    keep = select_images(sims, class_pos=0, keep_frac=0.5)
    assert isinstance(keep, list), "return a list"
    assert [int(i) for i in keep] == [2, 5, 0], f"got {keep}, expected [2, 5, 0] (best 3 on-class, best first)"
    assert [int(i) for i in select_images(sims, 0, 1.0)] == [2, 5, 0, 3], "keep_frac=1.0 keeps all on-class images"


def main():
    chosen = [int(a) for a in sys.argv[1:]] or list(range(1, 11))
    names = {1: "data.build_transforms", 2: "data.sample_k_shot", 3: "models.build_model",
             4: "evaluate.predict", 5: "evaluate.compute_metrics", 6: "train_classifier.train_step",
             7: "train_classifier.EarlyStopper", 8: "train_lora.diffusion_loss",
             9: "generate.make_images", 10: "clip_filter.select_images"}
    passed = 0
    for n in chosen:
        try:
            globals()[f"check_{n}"]()
            status = "PASS"; passed += 1
        except NotImplementedError:
            status = "NOT DONE"
        except ImportError as e:
            status = f"SKIPPED (missing package: {e.name})"
        except Exception as e:
            status = f"FAIL  {type(e).__name__}: {e}"
        print(f"TODO {n:>2} {names[n]:<32} {status}")
    print(f"\n{passed}/{len(chosen)} passing")


if __name__ == "__main__":
    main()
