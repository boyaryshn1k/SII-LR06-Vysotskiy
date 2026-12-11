"""Простой HTTP API на стандартной библиотеке (без внешних зависимостей).

Запуск:  python -m recsys.cli serve --port 8000
Затем:   http://127.0.0.1:8000/

Эндпоинты:
    GET  /health
    GET  /recommend?visitorid=123&n=10&model=item_item
    GET  /recommend?items=100,200,300&n=10
    POST /recommend   {"visitorid": 123, "n": 10}  |  {"items": [1,2], "n": 10}
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .artifacts import Artifacts
from .config import Config
from .service import RecommenderService

INDEX_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Рекомендательный сервис — ЛР 8, вариант 7</title>
<style>
  body { font-family: system-ui, Segoe UI, sans-serif; margin: 0; background: #f6f7f9; color: #1b1f24; }
  main { max-width: 900px; margin: 0 auto; padding: 28px 20px 60px; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  .sub { color: #5b6673; font-size: 14px; margin-bottom: 22px; }
  .card { background: #fff; border: 1px solid #e3e7ee; border-radius: 10px; padding: 18px; margin-bottom: 18px; }
  label { display: block; font-size: 13px; color: #5b6673; margin-bottom: 6px; }
  input, select { width: 100%; box-sizing: border-box; padding: 9px 11px; border: 1px solid #cfd6e0;
                  border-radius: 7px; font-size: 14px; margin-bottom: 12px; background: #fff; }
  .row { display: flex; gap: 12px; }
  .row > div { flex: 1; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 7px; padding: 10px 18px;
           font-size: 14px; cursor: pointer; }
  button:hover { background: #1d4ed8; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #eef1f5; }
  th { color: #5b6673; font-weight: 600; font-size: 12px; text-transform: uppercase; }
  td.num { font-variant-numeric: tabular-nums; }
  .chip { display: inline-block; background: #eef2ff; color: #3730a3; border-radius: 999px;
          padding: 2px 9px; font-size: 12px; }
  .muted { color: #7b8794; font-size: 13px; }
  pre { background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow: auto; font-size: 12.5px; }
</style>
</head>
<body>
<main>
  <h1>Рекомендательный сервис товаров</h1>
  <div class="sub">Лабораторная работа № 8, вариант 7 — временной decay (half-life)
    &middot; visitorid % 30 = 6 &middot; Top-10</div>

  <div class="card">
    <div class="row">
      <div>
        <label>visitorid (история пользователя)</label>
        <input id="visitor" placeholder="например, 123456" inputmode="numeric">
      </div>
      <div>
        <label>или товары сессии (через запятую)</label>
        <input id="items" placeholder="100, 200, 300">
      </div>
    </div>
    <div class="row">
      <div>
        <label>Модель</label>
        <select id="model">
          <option value="item_item">item-item / co-visitation</option>
          <option value="popularity">популярностный baseline</option>
        </select>
      </div>
      <div>
        <label>Top-N</label>
        <input id="n" value="10" inputmode="numeric">
      </div>
    </div>
    <button id="go">Получить рекомендации</button>
  </div>

  <div class="card" id="out" hidden></div>
</main>
<script>
const $ = (id) => document.getElementById(id);
async function run() {
  const q = new URLSearchParams();
  const v = $('visitor').value.trim();
  const it = $('items').value.trim();
  if (!v && !it) { $('out').hidden = false; $('out').textContent = 'Укажите visitorid или список товаров'; return; }
  if (v) q.set('visitorid', v);
  if (it) q.set('items', it);
  q.set('model', $('model').value);
  q.set('n', $('n').value || '10');
  const resp = await fetch('/recommend?' + q.toString());
  const data = await resp.json();
  const out = $('out');
  out.hidden = false;
  if (data.error) { out.innerHTML = '<b>Ошибка:</b> ' + data.error; return; }
  const ctx = (data.context || []).map(c => c.itemid + ' (' + c.weight.toFixed(2) + ')').join(', ')
              || '<span class="muted">контекст пуст — сработал fallback</span>';
  let rows = data.items.map(i => `<tr>
      <td class="num">${i.rank}</td>
      <td class="num">${i.itemid}</td>
      <td class="num">${i.score.toFixed(4)}</td>
      <td><span class="chip">${i.source}</span></td>
    </tr>`).join('');
  out.innerHTML = `<div class="muted" style="margin-bottom:10px">
      модель: <b>${data.model}</b> &middot; ${data.session} &middot; исключено товаров: ${data.excluded_count}</div>
    <div class="muted" style="margin-bottom:14px">контекст (decay-веса): ${ctx}</div>
    <table><thead><tr><th>#</th><th>itemid</th><th>score</th><th>источник</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}
$('go').addEventListener('click', run);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    service: RecommenderService
    server_version = "RecSysLab7/1.0"

    # ------------------------------------------------------------------ utils
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        self._send(
            code,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def log_message(self, fmt: str, *args) -> None:  # тише в консоли
        print(f"[api] {self.address_string()} {fmt % args}")

    # ------------------------------------------------------------------ routes
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if path == "/":
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/health":
            self._json({"status": "ok", **self.service.info()})
            return
        if path in ("/recommend", "/popular"):
            try:
                payload = self._payload_from_query(query, path)
                self._json(payload)
            except (ValueError, TypeError) as exc:
                self._json({"error": str(exc)}, 400)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        if parsed.path.rstrip("/") != "/recommend":
            self._json({"error": "not found"}, 404)
            return
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
            payload = self.service.recommend(
                visitorid=body.get("visitorid"),
                items=body.get("items"),
                n=int(body.get("n", 10)),
                model=body.get("model", "item_item"),
                explain=bool(body.get("explain", True)),
                pad_with_popularity=bool(body.get("pad_with_popularity", True)),
            )
            self._json(payload)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)

    # ------------------------------------------------------------------ helpers
    def _payload_from_query(self, query: dict, path: str) -> dict:
        def one(key: str) -> Optional[str]:
            values = query.get(key)
            return values[0] if values else None

        n = int(one("n") or 10)
        model = one("model") or ("popularity" if path == "/popular" else "item_item")
        explain = (one("explain") or "1") not in ("0", "false", "no")

        visitor_raw = one("visitorid") or one("visitor")
        visitorid = int(visitor_raw) if visitor_raw else None

        items: list[int] = []
        raw_items = one("items")
        if raw_items:
            items = [int(x) for x in raw_items.replace(";", ",").split(",") if x.strip()]

        if visitorid is None and not items:
            raise ValueError("Укажите visitorid или items")
        return self.service.recommend(
            visitorid=visitorid,
            items=items or None,
            n=n,
            model=model,
            explain=explain,
        )


def make_server(artifacts: Artifacts, config: Config, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    service = RecommenderService(artifacts, config)

    class BoundHandler(Handler):
        pass

    BoundHandler.service = service
    httpd = ThreadingHTTPServer((host, port), BoundHandler)
    return httpd


def serve(artifacts: Artifacts, config: Config, host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = make_server(artifacts, config, host, port)
    info = RecommenderService(artifacts, config).info()
    print(f"HTTP API: http://{host}:{port}/  (Ctrl+C для остановки)")
    print(f"  вариант {info['variant']} · {info['target_rule']} · "
          f"half-life {info['half_life_days']} дн.")
    print(f"  товаров: {info['popularity_items']:,}, рёбер: {info['item_item_edges']:,}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        httpd.server_close()
