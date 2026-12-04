'use strict';
/**
 * 建一张 krea2-t2i 文生图测试单，用来验证图+视频双实例 split 分工。
 * 文生图不需要参考图，建单后直接 start。
 */
const fs = require('fs');
const path = require('path');
// 本机路径从环境变量读，仓库里不写死；BRIDGE_ENV 指向含 IB_BASE/UI_KEY/PC_TOKEN 的 .env。
const BRIDGE_ENV = process.env.BRIDGE_ENV || path.join(__dirname, 'bridge.env');

const env = {};
for (const l of fs.readFileSync(BRIDGE_ENV, 'utf8').split(/\r?\n/)) {
  const m = /^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$/.exec(l);
  if (m) env[m[1]] = m[2];
}
const BASE = String(env.IB_BASE || '').replace(/\/+$/, '');
const UI = env.UI_KEY || '';
if (!BASE || !UI) throw new Error('bridge.env 缺 IB_BASE/UI_KEY');

const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
async function req(p, { method = 'GET', body, headers = {}, timeout = 60000 } = {}) {
  const h = { ...headers };
  if (!h['x-ui-key']) h['x-ui-key'] = UI;
  if (body !== undefined) h['Content-Type'] = 'application/json';
  const r = await fetch(BASE + p, { method, headers: h,
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeout) });
  const txt = await r.text();
  let json = null; try { json = JSON.parse(txt); } catch {}
  return { ok: r.ok, status: r.status, json, text: txt };
}

const PROMPT = 'a realistic portrait photo of a young asian woman in soft window light, natural skin texture, shallow depth of field, 35mm film';

(async () => {
  try {
    const c = await req('/api/job', { method: 'POST',
      body: { presetId: 'krea2-t2i', text: PROMPT, megapixels: 1.0,
              aspect: '9:16 (Portrait Widescreen)' } });
    if (!c.ok || !c.json || !c.json.id) throw new Error('建单失败 ' + c.status + ' ' + c.text.slice(0, 200));
    const id = c.json.id;
    log('已建图单', id);

    const st = await req('/api/job/' + id + '/start', {
      method: 'POST', body: { needSlots: [], noPrepare: true } });
    log('已 start', st.status, st.text.slice(0, 160));
    if (!st.ok) throw new Error('start 失败');

    console.log('JOB_ID=' + id);
  } catch (e) {
    log('异常：' + e.message);
    process.exit(1);
  }
})();
