# Reproduce the Muse shard pilot

Use these diagnostic programs to repeat the [shard measurements](../REPORT.md#single-shard-pilot). They write no checkpoint. Use one authorized idle GB10 with the [verified scope limits](../../../docs/specification/runtime/memory-guard.md#check-the-scope), a user systemd session and a fresh directory under `artifacts/`. Review the pinned sources and programs before running them.

## Layout and inputs

Use `203` for [FITQ 2.0.3](https://github.com/Morrowmake/fitq/tree/89054defccbbf3528b0dfc81fb4bc19e6ebd53eb), `204` for [FITQ 2.0.4](https://github.com/Morrowmake/fitq/tree/96a9c26270c7af8ac18615ee94e4cc1f45f9fd1f) and `venv` for the [isolated CUDA environment](../../../docs/specification/quantization/fitq-muse.md#setup). Both releases read the 2.0.4 calibration and evaluation records. Put `config.json`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and the entire second shard from the [pinned model](../README.md#identify-the-source) in `muse/`. Match the Git object IDs or LFS SHA-256 values in [measurements.json](measurements.json). The checkpoint index describes the full source. Do not use this partial directory for the full-model check. The two-block comparison stops execution before block 2.

For the planner, make a separate directory called `headers/` with the configuration and index. In each of the 12 safetensors files retain only the eight-byte little-endian length and the following JSON header bytes. Verify all offset ranges against the pinned file sizes and match the names to the index. The FITQ planner reads only these headers. Its JSON includes the input path, so use the literal name `headers` for a byte comparison.

## Assemble the three programs

Copy this page and [the measurement file](measurements.json) into the new directory. From there run the following Python block once. It assembles the shared sections below and checks each source digest against the exact program executed on the Spark. The files are created exclusively.

```python
from pathlib import Path
import hashlib, json, re
text = Path("spark-reproduction.md").read_text(encoding="utf-8")
parts = dict(re.findall(r"^### ([a-z_]+)\n\n`{3}python\n(.*?)^`{3}$", text, re.M | re.S))
hashes = json.loads(Path("measurements.json").read_text())["code_sha256"]
for name, branch in (("sample.py", "keys"), ("mlp.py", "mlp"), ("parity.py", "parity")):
    order = ["parity"] if branch == "parity" else [
        "shared", branch, "basis", "after_" + branch, "sweep", "report_" + branch
    ]
    content = "".join(parts[key] for key in order).encode()
    assert hashlib.sha256(content).hexdigest() == hashes[name]
    compile(content, name, "exec")
    with Path(name).open("xb") as fp:
        fp.write(content)
```

## Run the checks

Set `REPO` to the absolute path of this project. The example uses the compiler in `/usr/local/cuda/bin`. Keep build directories separate. For the recorded order, run both key tests, both adapter comparisons and then both feed-forward checks in reverse version order. Compare hashes and errors. Elapsed times and memory peaks can vary.

```bash
set -eu
set -C
export FROOT="$PWD" CUDA_HOME=/usr/local/cuda
export PATH="$FROOT/venv/bin:$CUDA_HOME/bin:$PATH"
export HF_HOME="$FROOT/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=12.1
export MAX_JOBS=4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$FROOT/cache" TRITON_CACHE_DIR="$FROOT/cache/triton"
export CUDA_CACHE_PATH="$FROOT/cuda" TORCH_EXTENSIONS_DIR="$FROOT/torch"
guard="$REPO/tools/run_under_memcap.sh"
systemctl --user show >/dev/null
for v in 203 204; do
  export PYTHONPATH="$FROOT/$v" FITQ_BUILD_DIR="$FROOT/build-$v" FITQ_CACHE_DIR="$FROOT/cache/$v"
  for w in 9 9.25 9.5 10 10.5 11; do
    CUDA_VISIBLE_DEVICES="" bash "$guard" "$FROOT/venv/bin/python" -B -m fitq plan headers --size "${w}G" --vision omit --json > "plan-$v-$w.json"
  done
done
run_pilot() {
  local v="$1"
  shift
  PYTHONPATH="$FROOT/$v" FITQ_BUILD_DIR="$FROOT/build-$v" FITQ_CACHE_DIR="$FROOT/cache/$v" \
    bash "$guard" "$FROOT/venv/bin/python" -Bu "$@"
}
for v in 203 204; do run_pilot "$v" sample.py "$v" fq3 fq3p5 fq4 fq2p5 fq2; done
for v in 203 204; do run_pilot "$v" parity.py; done
for v in 204 203; do run_pilot "$v" mlp.py "$v" fq2 fq1p75 fq1p5 fq2p5 fq3; done
```

Check the full plan JSON hashes against `plans`, the printed token hashes against `calib_ids_sha256` and `eval_ids_sha256`, the `RESULT` lines against `projection` and the `COMPARE` lines against `bf16`. Output indices 0, 1 and 2 correspond to the embedding and blocks 0 and 1. The block 3 assertion inspects arguments only.

## Source sections

### shared

```python
import gzip, json, os, sys, time, hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from safetensors import safe_open
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm, MuseGlimmerTextCenteredRMSNorm
from fitq.format.hadamard import Rotations, rotate_hessian, rotate_weight, unrotate_weight
from fitq.format.codes import CodeChoice
from fitq.convert.rounding import ldlq
from fitq.convert.runtime import build
import fitq
root=Path(os.environ['FROOT'])
rel=Path(sys.argv[1]).resolve()
assert Path(fitq.__file__).resolve().is_relative_to(rel)
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_grad_enabled(False)
print('environment',fitq.__file__,torch.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability(),flush=True)
d='cuda:0'
config=json.loads((root/'muse/config.json').read_text())['text_config']
tok=Tokenizer.from_file(str(root/'muse/tokenizer.json'))
def samples(split,n):
    bins={}
    records=set()
    with gzip.open(root/'204/fitq/text'/('default_'+split+'.jsonl.gz'),'rt') as fp:
        for line in fp:
            r=json.loads(line)
            b=bins.setdefault(r['domain'],[])
            if len(b)>=n:continue
            t=r.get('text') or '\n'.join(m['content'] for m in r['messages'] if isinstance(m.get('content'),str))
            if not t:continue
            b.extend(tok.encode(t,add_special_tokens=False).ids[:n-len(b)])
            records.add(r['root_key'])
            if len(bins)==7 and all(len(p)==n for p in bins.values()):break
    print(split,{k:len(v) for k,v in bins.items()},len(records),flush=True)
    assert len(bins)==7 and all(len(p)==n for p in bins.values())
    ids=torch.tensor([v for k,v in sorted(bins.items())],dtype=torch.long)
    print(split,hashlib.sha256(ids.numpy().tobytes()).hexdigest(),flush=True)
    return ids,records
cal,cr=samples('calib',1024)
test,tr=samples('eval',256)
assert not cr&tr
```

### keys

```python
prefix='model.language_model.'
name=prefix+'layers.0.self_attn.k_proj.weight'
with safe_open(root/'muse/model-00002-of-00012.safetensors',framework='pt',device='cpu') as src:
    E=src.get_tensor(prefix+'embed_tokens.weight')
    W=src.get_tensor(name).to(d).float()
    eps=config['rms_norm_eps']
    norm0=MuseGlimmerRMSNorm(eps=eps,with_scale=False).to(d)
    norm1=MuseGlimmerTextCenteredRMSNorm(config['hidden_size'],eps=eps).to(d)
    norm1.weight.data=src.get_tensor(prefix+'layers.0.input_layernorm.weight').to(d)
    def features(ids):return norm1(norm0(E[ids].to(d))).float()
    X=features(cal).flatten(0,1)
    Z=features(test)
print('features',X.size(),Z.size(),W.size(),eps,flush=True)
assert W.shape==(256,6656) and torch.isfinite(X).all()
rot=Rotations(42,d)
U=rot.get('L0.in.self_attn.q_proj',W.shape[1])
V=rot.get('L0.out.self_attn.k_proj',W.shape[0])
```

### mlp

```python
from fitq.convert.families.decoder import DecoderArch
from fitq.format.hadamard import RHT
adapter=DecoderArch(root/'muse',device=d,dtype=torch.bfloat16)
layer=adapter.build_layer(0).eval()
name='model.language_model.layers.0.mlp.up_proj.weight'
W=layer.mlp.up_proj.weight.data[:512].float()
G=layer.mlp.gate_proj.weight.data[:512].float()
seen=[]
def observe(mod,args):
    seen.append(args[0].detach().float())
hook=layer.mlp.up_proj.register_forward_pre_hook(observe)
def features(ids):
    seen.clear()
    h=adapter.embed(ids.to(d))
    adapter.run_layer(layer,0,h)
    assert len(seen)==1
    return seen[0]
X=features(cal).flatten(0,1)
Z=features(test)
hook.remove()
print('features',X.size(),Z.size(),W.size(),flush=True)
assert W.shape==(512,6656) and torch.isfinite(X).all()
rot=Rotations(42,d)
U=rot.get('L0.in.mlp.gate_proj',W.shape[1])
V0=rot.get('L0.out.mlp.up_proj',layer.mlp.up_proj.weight.shape[0])
assert V0.b==512
V=RHT.from_signs((V0.signs[:512]<0).cpu(),V0.b,device=d)
```

### basis

```python
R=rotate_weight(W,U,V).contiguous()
H=rotate_hessian((X.T@X)/X.size(0),U).contiguous()
def relerr(a,b):return float((a-b).norm()/b.norm())
back=relerr(unrotate_weight(R,U,V),W)
print('rotation',U.b,V.b,back,flush=True)
assert back<1e-5
Y=Z@W.T
```

### after_keys

```python
def post(y):
    return norm0(y.view(*y.shape[:-1],-1,128)).flatten(-2)
```

### after_mlp

```python
def post(y):
    return torch.nn.functional.silu(Z@G.T)*y
```

### sweep

```python
for code in sys.argv[2:]:
    cc=CodeChoice(code,effort='1x',snapshot='2.0',starts=1)
    quantizer=cc.quantizer(name,fp32_scales=True,srow_refit=True)
    torch.cuda.synchronize()
    start=time.monotonic()
    Qr=ldlq(R.clone(),H.clone(),quantizer,damp=0.01,lazy=128,what=name)
    Q=unrotate_weight(Qr,U,V)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    assert torch.isfinite(Q).all()
    A=Z@Q.T
```

### report_keys

```python
    result=dict(code=code,keep=cc.keep,seconds=round(elapsed,4),relative_weight_error=relerr(Q,W),relative_key_error=relerr(A,Y),normalized_key_error=relerr(post(A),post(Y)),key_cosine=float(torch.nn.functional.cosine_similarity(A,Y,dim=-1).mean()),sha256=hashlib.sha256(Q.cpu().numpy().tobytes()).hexdigest(),peak_bytes=torch.cuda.max_memory_allocated())
    print('RESULT '+json.dumps(result),flush=True)
```

### report_mlp

```python
    result=dict(code=code,keep=cc.keep,seconds=round(elapsed,4),relative_weight_error=relerr(Q,W),relative_up_error=relerr(A,Y),gated_error=relerr(post(A),post(Y)),up_cosine=float(torch.nn.functional.cosine_similarity(A,Y,dim=-1).mean()),sha256=hashlib.sha256(Q.cpu().numpy().tobytes()).hexdigest(),peak_bytes=torch.cuda.max_memory_allocated())
    print('RESULT '+json.dumps(result),flush=True)
```

### parity

```python
import sys,json,gzip,os
from pathlib import Path
import torch
from tokenizers import Tokenizer
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf
from fitq.convert.families.decoder import DecoderArch
import fitq
torch.set_grad_enabled(False)
torch.manual_seed(42)
d='cuda:0'
print('build',fitq.__file__,torch.__version__,flush=True)
path=Path('muse')
tc=AutoConfig.from_pretrained(path,local_files_only=True).text_config
tc._attn_implementation='sdpa'
tc.use_cache=False
adapter=DecoderArch(path,device=d,dtype=torch.bfloat16)
tok=Tokenizer.from_file('muse/tokenizer.json')
ids=[]
for line in gzip.open('204/fitq/text/default_eval.jsonl.gz','rt'):
 r=json.loads(line)
 text=r.get('text') or '\n'.join(m['content'] for m in r['messages'] if isinstance(m.get('content'),str))
 ids.extend(tok.encode(text,add_special_tokens=False).ids)
 if len(ids)>=2049:break
assert len(ids)>=2049
with torch.device("meta"):
 ref=hf.MuseGlimmerTextModel(tc)
ref=ref.eval()
ref.rotary_emb=hf.MuseGlimmerTextRotaryEmbedding(tc).to(d)
with safe_open(path/'model-00002-of-00012.safetensors',framework='pt',device='cpu') as src:
 for key,w in ref.named_parameters():
    if key=='embed_tokens.weight' or key.startswith(('layers.0.','layers.1.')):
        parent,attr=key.rsplit('.',1)
        setattr(ref.get_submodule(parent),attr,torch.nn.Parameter(src.get_tensor('model.language_model.'+key).to(d),requires_grad=False))
layers=[adapter.build_layer(i).eval() for i in [0,1]]
seen=[]
class End(Exception):pass
def save0(mod,inputs,out):
 seen.append(out)
def save1(mod,inputs,out):
 seen.append(out)
 raise End()
ref.embed_tokens.register_forward_hook(save0)
ref.layers[0].register_forward_hook(save0)
ref.layers[1].register_forward_hook(save1)
for n in [32,2048,2049]:
 tokens=torch.tensor([ids[:n]],dtype=torch.long,device=d)
 seen.clear()
 try:ref(tokens,use_cache=False)
 except End:pass
 assert len(seen)==3
 h=adapter.embed(tokens)
 actual=[h]
 for i,layer in enumerate(layers):
    h=adapter.run_layer(layer,i,h)
    actual.append(h)
 for idx,(left,right) in enumerate(zip(seen,actual)):
    assert left.shape==right.shape and torch.isfinite(left).all() and torch.isfinite(right).all()
    diff=left.float()-right.float()
    print('COMPARE',n,idx,left.dtype,right.dtype,int(diff.count_nonzero()),float(diff.abs().max()),float(diff.norm()/left.float().norm()),flush=True)
 assert adapter.layer_kwargs_for(3,1,n)['position_embeddings'] is None
print('completed torch allocated peak',torch.cuda.max_memory_allocated())
```
