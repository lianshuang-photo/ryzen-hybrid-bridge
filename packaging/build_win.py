from pathlib import Path
import hashlib, json, re, shutil, subprocess, sys, tarfile, zipfile
import pefile

def run(*args):
    subprocess.run(list(map(str,args)), check=True)

def get(url, path, sha=None):
    run('curl.exe','-fLsS','--retry','3',url,'-o',path)
    if sha and hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
        raise ValueError(path)
    if path.endswith('.zip'):
        with zipfile.ZipFile(path) as z: z.extractall(path[:-4])

p=Path('package')
p.mkdir()
flm='c8106a253a557c6641b4de792a3281d91637efa5'
llama='59b716523f1ba73be12a9f0f51eb4c072b7fa523'
xrt='77c7088d804602a53c3eb489b9cb37b709bcd751'
for repo,rev,d,parts in [
    ('ROCm/FastFlowLM',flm,'flm',['src/include','src/lib/xrt','.github/windows-deps']),
    ('Xilinx/XRT',xrt,'xrt',['src/runtime_src/core/include']),
    ('ggml-org/llama.cpp',llama,'llama',['include','ggml/include','LICENSE'])]:
    get(f'https://codeload.github.com/{repo}/tar.gz/{rev}', d+'.tgz')
    Path(d).mkdir()
    with tarfile.open(d+'.tgz') as a:
        for m in a:
            name=m.name.partition('/')[2]
            if m.isfile() and any(name==s or name.startswith(s+'/') for s in parts):
                dest=Path(d,name)
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(a.extractfile(m).read())
get('https://github.com/ROCm/FastFlowLM/releases/download/v1.0.15/fastflowlm_1.0.15_windows_amd64.zip','amd.zip','1fc900702332c9570e3f7aa443d4397a850474f3c70ae963e532a68b2fc42760')
get('https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-vulkan-x64.zip','vk.zip','773341304d3cec928b746586ecc2d7d08a8a03e12dbaef13bc01b5353b1de87e')
amd=next(Path('amd').rglob('flm.exe')).parent
vk=next(Path('vk').rglob('llama.dll')).parent
print('AMD',list(amd.iterdir()),flush=True)
for f in amd.iterdir():
    if f.is_file() and f.suffix.lower() in ['.json','.txt','.dll','.md']: shutil.copy(f,p)
for folder in ('bin','share'):
    if (amd/folder).exists(): shutil.copytree(amd/folder,p/folder)
folder=Path('xclbins/Qwen3.5-4B-NPU2')
shutil.copytree(amd/folder,p/folder)
for name in ['LICENSE_BINARY.txt','LICENSE_RUNTIME.txt','THIRD_PARTY_NOTICES.txt']:
    if not (p/name).exists(): shutil.copy(next(Path('amd').rglob(name)),p)
shutil.copy('LICENSE',p)
shutil.copy('llama/LICENSE',p/'LICENSE.llama.cpp')
for name in ['llama','ggml','ggml-base']:
    dll=vk/(name+'.dll')
    shutil.copy(dll,p)
    exports=[s.name.decode() for s in pefile.PE(str(dll)).DIRECTORY_ENTRY_EXPORT.symbols if s.name and s.name.startswith((b'llama_',b'ggml_'))]
    Path(name+'.def').write_text('LIBRARY '+dll.name+'\nEXPORTS\n'+'\n'.join(exports)+'\n')
    run('lld-link','/lib','/machine:x64','/def:'+name+'.def','/out:'+name+'.lib')
shutil.copy(vk/'ggml-vulkan.dll',p/'vulkan.dll')
shutil.copy(vk/'ggml-cpu-zen4.dll',p/'cpu.dll')
for f in vk.glob('LICENSE*'): shutil.copy(f,p/f.name.replace('LICENSE','LICENSE.vulkan',1))
for f in vk.glob('*.dll'):
    if f.name.lower().startswith(('libomp','libgomp','libwinpthread','libgcc','libstdc++')): shutil.copy(f,p)
xrtinc=Path('xrt/src/runtime_src/core/include')
shutil.copy('flm/.github/windows-deps/xrt_version.h',xrtinc/'xrt/detail/version.h')
run('lld-link','/lib','/machine:x64','/def:flm/.github/windows-deps/xrt_coreutil.def','/out:xrt_coreutil.lib')
# Stock Windows v1.0.15 has a pointer-sized base before the saved hybrid state.
s=Path('src/flm_worker.cpp').read_text(encoding='utf-8')
before='reinterpret_cast<const hybrid_engine_state*>(dst->state.get())'
assert s.count(before)==1
# clang-cl does not link the GNU compiler-rt CPU detection globals.
i=s.index('        __builtin_cpu_init();')
j=s.index('    }();', i)
s=s[:i]+'''        int regs[4];
        __cpuid(regs, 1);
        const unsigned mask = (1u << 27) | (1u << 28) | (1u << 29);
        if ((regs[2] & mask) != mask || (_xgetbv(0) & 0xe6) != 0xe6) return false;
        __cpuidex(regs, 7, 0);
        const unsigned avx512 = (1u << 16) | (1u << 30) | (1u << 31);
        return (regs[1] & avx512) == avx512;
''' + s[j:]
s='#include <intrin.h>\n'+s
Path('packaging/flm_worker.cpp').write_text(s.replace(before,'reinterpret_cast<const hybrid_engine_state*>(reinterpret_cast<const unsigned char*>(dst->state.get()) + sizeof(void*))'),encoding='utf-8')
cl=['clang-cl','/nologo','-fuse-ld=lld','/utf-8','/O2','/MD','/EHsc','/Zc:__cplusplus']
run(*cl,'/std:c++20','/D__WINDOWS__','/DDISABLE_ABI_CHECK=1','/DUSEAVX2=1','/DUSEAVX512=1','/arch:AVX512','/Iflm/src/include','/I'+str(xrtinc),'/Fe:package/flm.exe','packaging/flm_windows.cpp','flm/src/lib/xrt/qwen3_5vl_npu.lib','flm/src/lib/xrt/q4_npu_eXpress.lib','xrt_coreutil.lib','flm/src/lib/xrt/aiebu_static.lib')
run(*cl,'/std:c++17','/Illama/include','/Illama/ggml/include','/Fe:package/vulkan-worker.exe','src/vulkan_worker.cpp','llama.lib','ggml.lib','ggml-base.lib')
run(sys.executable,'-m','PyInstaller','--onefile','--name','bridge','--distpath',p,'tools/run.py')
run(p/'bridge.exe','--help')
import importlib.metadata
shutil.copy(Path(sys.base_prefix)/'LICENSE.txt',p/'LICENSE.python.txt')
for dep in ('numpy','pyinstaller'):
    info=importlib.metadata.distribution(dep)
    for f in info.files:
        if '.dist-info/licenses/' in str(f):
            dest=p/'notices'/dep/Path(*f.parts[2:])
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy(info.locate_file(f),dest)

for file in [p/n for n in ['flm.exe','vulkan-worker.exe','cpu.dll','vulkan.dll','llama.dll','ggml.dll','ggml-base.dll','qwen3_5vl_npu.dll','q4_npu_eXpress.dll']]:
    dlls=[i.dll.decode() for i in pefile.PE(str(file),fast_load=False).DIRECTORY_ENTRY_IMPORT]
    print(file,dlls,flush=True)
(p/'package.json').write_text(json.dumps(dict(name='ryzen-hybrid-bridge-win32-x64',version='0.1.1',os=['win32'],cpu=['x64'],bin={'bridge':'bridge.exe'},license='SEE LICENSE IN LICENSE',private=True),indent=2))
with tarfile.open('ryzen-hybrid-bridge-win32-x64.tgz','w:gz') as archive: archive.add(p)
