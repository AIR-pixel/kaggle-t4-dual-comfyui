'use strict';
/**
 * 按需唤醒 Kaggle 上的 B worker。
 *
 *   node wake-kaggle.js models    核对本机 5 个模型文件（上传 Dataset 前跑一次）
 *   node wake-kaggle.js push      触发一次（重新 push 会取消在跑的旧版本）
 *   node wake-kaggle.js status    查最近一次运行状态
 *   node wake-kaggle.js logs      跟随实时日志，用来量冷启动
 *
 * 必填环境变量（也可写进同目录 local.env，KEY=VALUE 一行一条）：
 *   KAGGLE_USER       你的 Kaggle 用户名
 *   KAGGLE_DATASET    私有模型 Dataset 的 slug，形如 user/krea2-models
 * 认证（二选一，脚本只检查存在性，不读取内容）：
 *   KAGGLE_API_TOKEN  新版 KGAT_ 开头的 token
 *   ~/.kaggle/kaggle.json 或 ~/.kaggle/access_token
 *
 * 推送前会按这些值改写同目录的 kernel-metadata.json。
 * 注意：GPU 配额按 30 分钟递增扣，别一单一次 push。
 */

const fs = require('fs');
const path = require('path');
const os = require('os');
const { spawn, spawnSync } = require('child_process');

const DIR = __dirname;
const META = path.join(DIR, 'kernel-metadata.json');

(function loadLocalEnv() {
  const f = path.join(DIR, 'local.env');
  if (!fs.existsSync(f)) return;
  for (const line of fs.readFileSync(f, 'utf8').split(/\r?\n/)) {
    if (!line || line.trim().startsWith('#')) continue;
    const m = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/.exec(line);
    if (m && process.env[m[1]] === undefined) process.env[m[1]] = m[2];
  }
})();

// 四个槽位，每个对应一个独立 kernel：
//   a1/a2 = 账号一的两个并发会话（Kaggle 单账号最多 2 个 batch session）
//   b1/b2 = 账号二的两个并发会话
// 每个 slot 有独立 slug，这样 kernels status 能准确查各自状态——中转站的
// cloudWorker 只有单个对象，分不出多会话，只能靠本地按 slot 管。
//   node wake-kaggle.js push --slot a2
//   node wake-kaggle.js auto            （按队列深度自动拉起/不拉起）
const SLOT = (() => {
  const i = process.argv.indexOf('--slot');
  const v = (i > -1 && process.argv[i + 1]) ? String(process.argv[i + 1]).trim() : '';
  if (v) return v;
  // 兼容老的 --account 写法
  const ai = process.argv.indexOf('--account');
  const acc = (ai > -1 && process.argv[ai + 1]) ? String(process.argv[ai + 1]).trim() : '1';
  return acc === '2' ? 'b1' : 'a1';
})();
const IS2 = SLOT[0] === 'b';
const SLOT_IDX = SLOT[1] === '2' ? 2 : 1;

const USER = ((IS2 ? process.env.KAGGLE_USER2 : process.env.KAGGLE_USER) || '').trim();
const DATASET = ((IS2 ? process.env.KAGGLE_DATASET2 : process.env.KAGGLE_DATASET) || '').trim();
// 账号二用独立 token；只设进程环境变量，不落盘到 ~/.kaggle
const TOKEN = ((IS2 ? process.env.KAGGLE_API_TOKEN2 : process.env.KAGGLE_API_TOKEN) || '').trim();
// 账号二沿用它自己的 slug（local.env 里的 KAGGLE_SLUG2，形如 -b 后缀），
// 账号一第一个会话用默认名，第二个会话加 -2 后缀，避免撞车。
const SLUG_NAME = IS2
  ? (process.env.KAGGLE_SLUG2 || 'instabox-krea2-cloud-b')
  : (SLOT_IDX === 1 ? (process.env.KAGGLE_SLUG1 || 'instabox-krea2-cloud')
                    : 'instabox-krea2-cloud-2');
const SLUG = USER + '/' + SLUG_NAME;

function die(msg) {
  console.error('[fatal] ' + msg);
  process.exit(1);
}

function findKaggle() {
  const cands = [
    path.join(__dirname, '..', '.kaggle-venv', 'Scripts', 'kaggle.exe'),
    'C:\\Program Files\\ComfyUI-aki-v3\\python\\Scripts\\kaggle.exe',
    path.join(os.homedir(), 'AppData', 'Roaming', 'Python', 'Scripts', 'kaggle.exe'),
  ];
  // 完整路径直接看文件在不在，别交给 shell（路径里的空格会被拆开）
  for (const c of cands) {
    if (fs.existsSync(c)) return c;
  }
  const r = spawnSync('kaggle', ['--version'], { shell: process.platform === 'win32' });
  if (!r.error && r.status === 0) return 'kaggle';
  die(
    '没找到 kaggle CLI。用本机自带的 Python 装一次：\n' +
    '  & "C:\\Program Files\\ComfyUI-aki-v3\\python\\python.exe" -m pip install kaggle\n' +
    '装完重新打开一个终端再跑本脚本（或把 KAGGLE_BIN 指向 kaggle.exe）。'
  );
}

function checkAuth() {
  if (TOKEN) return;                       // 账号二：用 KAGGLE_API_TOKEN2
  if (process.env.KAGGLE_API_TOKEN) return;
  const k = path.join(os.homedir(), '.kaggle');
  if (fs.existsSync(path.join(k, 'kaggle.json')) ||
      fs.existsSync(path.join(k, 'access_token'))) return;
  die(
    '没有 Kaggle 凭据。去 kaggle.com -> Account -> Create New API Token，\n' +
    '把下载的 kaggle.json 放到 ' + k + '，或设 KAGGLE_API_TOKEN 环境变量。\n' +
    (IS2 ? '账号二需要 KAGGLE_API_TOKEN2（KGAT_ 开头）。' : '')
  );
}

function prepare() {
  if (!USER) die('缺 KAGGLE_USER（你的 Kaggle 用户名），可写进 local.env');
  // KAGGLE_DATASET 允许为空：模型走 HF 直拉时不挂任何 Dataset。
  // 实测 Kaggle 挂载 35GB 要 40 分钟以上，HF 内网直拉只要 100 秒。
  const m = JSON.parse(fs.readFileSync(META, 'utf8'));
  m.id = SLUG;
  m.title = SLUG_NAME;
  m.code_file = 'main.py';
  m.language = 'python';
  m.kernel_type = 'script';
  m.is_private = true;
  // 这三项写死：只写 enable_gpu 会被分到 1x P100(sm_60)，默认 torch 缺 kernel
  m.enable_gpu = true;
  m.enable_internet = true;
  m.machine_shape = 'NvidiaTeslaT4';
  m.dataset_sources = DATASET.split(',').map((s) => s.trim()).filter(Boolean);
  fs.writeFileSync(META, JSON.stringify(m, null, 2) + '\n');
  // Kaggle script kernel 读不到本机环境变量，把模型来源直接注入 main.py。
  // 正则匹配任意当前值，重复 push 是幂等的。
  const ms = (process.env.MODEL_SOURCE || 'auto').trim();
  const mp = path.join(DIR, 'main.py');
  const src = fs.readFileSync(mp, 'utf8');
  const out = src.replace(/MODEL_SOURCE = os\.environ\.get\('MODEL_SOURCE', '[^']*'\)/,
    "MODEL_SOURCE = os.environ.get('MODEL_SOURCE', '" + ms + "')");
  if (out !== src) fs.writeFileSync(mp, out);
  console.log('[ok] kernel      ' + SLUG);
  console.log('[ok] modelSource ' + ms);
  console.log('[ok] dataset     ' + DATASET);
  console.log('[ok] accelerator NvidiaTeslaT4 (2x T4), internet on');
}

// 账号二用独立 token：只在子进程环境里覆盖，不动 ~/.kaggle 的全局凭据
function childEnv() {
  const env = Object.assign({}, process.env);
  if (TOKEN) env.KAGGLE_API_TOKEN = TOKEN;
  return env;
}

function run(bin, args) {
  // Windows 的 shell:true 会把带空格的 exe 路径拆开，得自己加引号
  const exe = (process.platform === 'win32' && /\s/.test(bin) && !bin.startsWith('"'))
    ? '"' + bin + '"' : bin;
  const r = spawn(exe, args, {
    stdio: 'inherit',
    shell: process.platform === 'win32',
    env: childEnv(),
  });
  r.on('exit', (code) => process.exit(code === null ? 1 : code));
}

// ── 多会话调度 ────────────────────────────────────────────────────
// 中转站的 /api/queue 只有单个 cloudWorker 对象，分不出有几个会话在线，
// 所以调度只能靠本地：每个 slot 一个独立 kernel，用 kernels status 逐个查。
const SLOT_ALL = ['a1', 'a2', 'b1', 'b2'];

function slotCfg(slot) {
  const is2 = slot[0] === 'b';
  const idx = slot[1] === '2' ? 2 : 1;
  const user = (is2 ? process.env.KAGGLE_USER2 : process.env.KAGGLE_USER || '').trim();
  const token = (is2 ? process.env.KAGGLE_API_TOKEN2 : process.env.KAGGLE_API_TOKEN || '').trim();
  const name = idx === 1 ? 'instabox-krea2-cloud' : 'instabox-krea2-cloud-2';
  return { is2, user, token, name, slug: user + '/' + name };
}

function slotEnv(cfg) {
  const env = Object.assign({}, process.env);
  if (cfg.token) env.KAGGLE_API_TOKEN = cfg.token;
  return env;
}

function slotStatus(cfg, kbin) {
  if (!cfg.user) return 'NOUSER';
  const r = spawnSync(kbin, ['kernels', 'status', cfg.slug],
                      { encoding: 'utf8', env: slotEnv(cfg) });
  const t = (r.stdout || '') + (r.stderr || '');
  const m = /KernelWorkerStatus\.(\w+)/.exec(t);
  if (m) return m[1];
  if (/404|not found|permission|forbidden/i.test(t)) return 'MISSING';
  return 'UNKNOWN';
}

function bridgePlan() {
  // 读 bridge.env 拿 IB_BASE / PC_TOKEN，问队列深度
  const f = process.env.BRIDGE_ENV || path.join(__dirname, 'bridge.env');
  if (!fs.existsSync(f)) return Promise.resolve(null);
  const env = {};
  for (const l of fs.readFileSync(f, 'utf8').split(/\r?\n/)) {
    const m = /^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$/.exec(l);
    if (m) env[m[1]] = m[2];
  }
  const base = String(env.IB_BASE || '').replace(/\/+$/, '');
  const pc = env.PC_TOKEN || '';
  if (!base || !pc) return Promise.resolve(null);
  return fetch(base + '/agent/plan', {
    headers: { Authorization: 'Bearer ' + pc },
    signal: AbortSignal.timeout(20000),
  }).then((r) => r.json()).catch(() => null);
}

function pushSlot(slot, kbin) {
  const cfg = slotCfg(slot);
  if (!cfg.user) { console.log('[auto] ' + slot + ' 没有用户名，跳过'); return; }
  // metadata 的 id 要改成这个 slot 的 slug，prepare() 只认当前进程的 SLUG
  const m = JSON.parse(fs.readFileSync(META, 'utf8'));
  m.id = cfg.slug;
  m.title = cfg.name;
  m.code_file = 'main.py';
  m.language = 'python';
  m.kernel_type = 'script';
  m.is_private = true;
  m.enable_gpu = true;
  m.enable_internet = true;
  m.machine_shape = 'NvidiaTeslaT4';
  fs.writeFileSync(META, JSON.stringify(m, null, 2) + '\n');
  console.log('[auto] push ' + slot + ' → ' + cfg.slug);
  const r = spawnSync(kbin, ['kernels', 'push', '-p', DIR,
                             '--accelerator', 'NvidiaTeslaT4', '--timeout', '12000'],
                      { stdio: 'inherit', env: slotEnv(cfg),
                        shell: process.platform === 'win32' });
  if (r.status !== 0) console.log('[auto] ' + slot + ' push 失败 code=' + r.status);
}

async function autoRun() {
  const kbin = process.env.KAGGLE_BIN || findKaggle();
  const once = process.argv.includes('--once');
  for (;;) {
    const plan = await bridgePlan();
    const n = plan ? Number(plan.total || 0) : 0;
    // 扩容阶梯：≤2 一个会话够用；3-4 开第二个；5-6 加账号二；7+ 全开。
    // 每多一个会话就是多一张卡在烧，但单条延迟降不下来，所以封顶 4 个。
    const want = n <= 0 ? []
      : n <= 2 ? ['a1']
      : n <= 4 ? ['a1', 'a2']
      : n <= 6 ? ['a1', 'a2', 'b1']
      : SLOT_ALL;
    console.log('[auto] ' + new Date().toISOString().slice(11, 19) +
                ' 队列 ' + n + ' 单 → 目标 ' + (want.join('+') || '全停'));
    for (const s of SLOT_ALL) {
      const cfg = slotCfg(s);
      const st = slotStatus(cfg, kbin);
      const alive = st === 'RUNNING' || st === 'QUEUED';
      if (want.includes(s) && !alive) pushSlot(s, kbin);
      else if (!want.includes(s) && alive)
        console.log('[auto] ' + s + ' 仍 ' + st + '，交给看门狗自退（最长 12 分钟）');
    }
    if (once) break;
    await new Promise((r) => setTimeout(r, 60000));
  }
}

const cmd = (process.argv[2] || 'push').toLowerCase();
// models 只扫本机文件，不需要 Kaggle CLI 和凭据
const bin = cmd === 'models' ? '' : (process.env.KAGGLE_BIN || findKaggle());
if (cmd !== 'models') checkAuth();

if (cmd === 'push') {
  // 防多实例：push 前先查 Kaggle 是否已有活跃 session。
  // QUEUED/RUNNING 时再 push 会新开一个 run，和旧的抢 2 个 GPU session 槽位，
  // 全部卡住还一直烧配额（2026-11-28 实测烧了 1.6h）。
  // 只有 CANCEL_ACKNOWLEDGED / COMPLETE / 查不到 才允许 push。
  const force = process.argv.includes('--force');
  if (!force) {
    const st = spawnSync(bin, ['kernels', 'status', SLUG],
                         { encoding: 'utf8', env: childEnv() });
    const txt = (st.stdout || '') + (st.stderr || '');
    const m = /KernelWorkerStatus\.(\w+)/.exec(txt);
    const state = m ? m[1] : null;
    if (state === 'QUEUED' || state === 'RUNNING') {
      die('Kaggle 已有活跃会话（' + state + '）。再 push 会开第二个实例抢 GPU 槽位。\n' +
          '  等它退出后再 push；确要强推用：node wake-kaggle.js push --force');
    }
    console.log('[ok] session check  ' + (state || 'none') + '（可 push）');
  } else {
    console.log('[!] --force 跳过 session 检查，可能开多个实例');
  }
  prepare();
  console.log('[i]  IB_BASE / PC_TOKEN 已内嵌在 main.py 的 EMBEDDED_BRIDGE，kernel 必须保持 private');
  console.log('[i]  冷启动测量：看日志里 "=== Kaggle B worker 启动" 到 "=== 开始领单" 的时间差');
  console.log('[i]  配额按 30 分钟递增扣，一次 push 尽量把队列跑空再收工\n');
  // 12000s > main.py 的 MAX_RUNTIME_S(10800)，留 20 分钟给收尾，别被 kernel timeout 腰斩
  run(bin, ['kernels', 'push', '-p', DIR,
            '--accelerator', 'NvidiaTeslaT4', '--timeout', '12000']);
} else if (cmd === 'auto') {
  // 按队列深度自动拉起/不拉起会话。--once 只跑一轮决策，方便先看它想干什么。
  autoRun().catch((e) => die('auto 失败：' + e.message));
} else if (cmd === 'models') {
  // 上传私有 Dataset 前核对本机这 5 个文件，免得传到 Kaggle 才发现少一个
  const root = process.env.COMFY_MODELS ||
    'C:\\Program Files\\ComfyUI-aki-v3\\ComfyUI\\models';
  const want = {
    'BSSDesirexKrea2_amateurSoft.safetensors': 'diffusion_models',
    'Krea2_DreamCos_Realism-MJ.safetensors': 'loras',
    'Krea_2_in_real_krea2_3320272_epoch_20.safetensors': 'loras',
    'qwen3-vl-4b-heretic_fp8_e4m3fn.safetensors': 'text_encoders',
    'Krea2-HD-vae.safetensors': 'vae',
  };
  let total = 0;
  let missing = 0;
  for (const [name, sub] of Object.entries(want)) {
    const f = path.join(root, sub, name);
    if (!fs.existsSync(f)) {
      console.log('  MISSING  ' + sub + '/' + name);
      missing++;
      continue;
    }
    const gb = fs.statSync(f).size / 1024 ** 3;
    total += gb;
    console.log('  %s GB  %s/%s', gb.toFixed(2).padStart(7), sub, name);
  }
  console.log('  ---- 合计 ' + total.toFixed(2) + ' GB，缺 ' + missing + ' 个');
  console.log('  把这 5 个文件传成私有 Dataset，dataset_sources 填它的 slug');
  if (missing) process.exit(1);
} else if (cmd === 'status') {
  if (!USER) die('缺 KAGGLE_USER');
  run(bin, ['kernels', 'status', SLUG]);
} else if (cmd === 'logs') {
  if (!USER) die('缺 KAGGLE_USER');
  run(bin, ['kernels', 'logs', SLUG, '--follow']);
} else {
  die('不认识的命令：' + cmd + '（可用 models / push / status / logs）');
}
