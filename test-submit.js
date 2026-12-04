'use strict';
/**
 * 只建一个 r2v 测试单：建单 -> 上传参考图 -> start，然后立刻退出。
 * 不动预设列表（test-r2v.js 会覆盖 /agent/presets，中途崩了会把预设洗掉）。
 * 用途：验 T4 上 --force-fp16 到底有没有生效。
 */
const fs = require('fs');
const path = require('path');
// 本机路径从环境变量读，仓库里不写死。BRIDGE_ENV 指向含 IB_BASE/UI_KEY/PC_TOKEN 的
// .env 文件；REF_IMAGE 是 r2v 测试用的首帧图。两者都不进 git。
const BRIDGE_ENV = process.env.BRIDGE_ENV || path.join(__dirname, 'bridge.env');
const REF_IMAGE = process.env.R2V_FRAME || path.join(__dirname, 'r2v-frame.png');

const env = {};
for (const l of fs.readFileSync(BRIDGE_ENV, 'utf8').split(/\r?\n/)) {
  const m = /^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$/.exec(l);
  if (m) env[m[1]] = m[2];
}
const BASE = String(env.IB_BASE || '').replace(/\/+$/, '');
const UI = env.UI_KEY || '';
if (!BASE || !UI) throw new Error('bridge.env 缺 IB_BASE/UI_KEY');

const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
async function req(p, { method = 'GET', body, raw, headers = {}, timeout = 60000 } = {}) {
  const h = { ...headers };
  if (!h['x-ui-key']) h['x-ui-key'] = UI;
  if (body !== undefined) h['Content-Type'] = 'application/json';
  const r = await fetch(BASE + p, { method, headers: h,
    body: raw || (body === undefined ? undefined : JSON.stringify(body)),
    signal: AbortSignal.timeout(timeout) });
  const txt = await r.text();
  let json = null; try { json = JSON.parse(txt); } catch {}
  return { ok: r.ok, status: r.status, json, text: txt };
}

// 和昨晚跑通的那单同规格：0.4MP / 5 秒 / 竖版，方便和 25 分钟那条直接对比
const PROMPT = 'a young woman standing in soft window light, gentle breeze moving her hair, subtle breathing, cinematic, shallow depth of field';

(async () => {
  try {
    const c = await req('/api/job', { method: 'POST',
      body: { presetId: 'h3-r2v-v2', text: PROMPT, megapixels: 0.4,
              seconds: 5, aspect: '9:16 (Portrait Widescreen)' } });
    if (!c.ok || !c.json || !c.json.id) throw new Error('建单失败 ' + c.status + ' ' + c.text.slice(0, 200));
    const id = c.json.id;
    log('已建单', id);

    const img = fs.readFileSync(REF_IMAGE);
    const up = await req('/api/job/' + id + '/media?slot=image&name=ref.png', {
      method: 'PUT', raw: img,
      headers: { 'Content-Type': 'application/octet-stream' }, timeout: 180000 });
    log('参考图上传', up.status, (img.length / 1024).toFixed(0) + 'KB');
    if (!up.ok) throw new Error('素材上传失败 ' + up.text.slice(0, 160));

    const st = await req('/api/job/' + id + '/start', {
      method: 'POST', body: { needSlots: ['image'], noPrepare: true } });
    log('已 start', st.status, st.text.slice(0, 160));
    if (!st.ok) throw new Error('start 失败');

    console.log('JOB_ID=' + id);
  } catch (e) {
    log('异常：' + e.message);
    process.exit(1);
  }
})();
