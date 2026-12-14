import test from "node:test";
import assert from "node:assert/strict";
import { LatestRequestGate } from "./requestOrder.ts";

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("geç biten eski analiz, yeni analizin sonucunu ve busy durumunu ezmez", async () => {
  const gate = new LatestRequestGate();
  const d1 = deferred();
  const d2 = deferred();

  let busy = false;
  let result = null;
  let error = null;
  const progressLog = [];

  const callbacks = {
    onStart: () => {
      busy = true;
      error = null;
    },
    onSuccess: (v) => {
      result = v;
    },
    onError: (e) => {
      result = null;
      error = String(e);
    },
    onFinish: () => {
      busy = false;
    },
  };

  let p1Current;
  const r1 = gate.run((isCurrent) => {
    p1Current = isCurrent;
    return d1.promise;
  }, callbacks);

  let p2Current;
  const r2 = gate.run((isCurrent) => {
    p2Current = isCurrent;
    return d2.promise;
  }, callbacks);

  assert.equal(busy, true);
  assert.equal(p1Current(), false, "eski isteğin ilerleme bildirimleri bastırılmalı");
  assert.equal(p2Current(), true);

  if (p1Current()) progressLog.push("r1");
  if (p2Current()) progressLog.push("r2");
  assert.deepEqual(progressLog, ["r2"]);

  // Yeni istek önce biter.
  d2.resolve("model-yeni");
  assert.equal(await r2, true);
  assert.equal(result, "model-yeni");
  assert.equal(busy, false);

  // Eski istek daha sonra biter; sonucu ve durumu bozmamalı.
  d1.resolve("model-eski");
  assert.equal(await r1, false);
  assert.equal(result, "model-yeni");
  assert.equal(error, null);
  assert.equal(busy, false);
});

test("geç hata veren eski analiz yeni sonucu silmez ve erken biten eski istek busy'yi kapatmaz", async () => {
  const gate = new LatestRequestGate();
  const d1 = deferred();
  const d2 = deferred();

  let busy = false;
  let result = null;
  let error = null;

  const callbacks = {
    onStart: () => {
      busy = true;
      error = null;
    },
    onSuccess: (v) => {
      result = v;
    },
    onError: (e) => {
      result = null;
      error = e instanceof Error ? e.message : String(e);
    },
    onFinish: () => {
      busy = false;
    },
  };

  const r1 = gate.run(() => d1.promise, callbacks);
  const r2 = gate.run(() => d2.promise, callbacks);

  // Eski istek yeni istek sürerken hata verir: busy hâlâ true kalmalı.
  d1.reject(new Error("eski hata"));
  assert.equal(await r1, false);
  assert.equal(busy, true);
  assert.equal(error, null);

  d2.resolve("model-2");
  assert.equal(await r2, true);
  assert.equal(result, "model-2");
  assert.equal(busy, false);
  assert.equal(error, null);
});
