import assert from 'node:assert/strict';
import { fitYoungPortrait, CHARACTER_AGE } from '../src/character/portrait.ts';
import { kafaKur, yasKonum, yasAlan } from '../src/kafes/kafa.ts';

const sample = new Float64Array([50,-60,55, -50,-60,55, 12,-60,55, 50,42,55, 50,-60,-10, 50,-140,55]);
const before = sample.slice();
fitYoungPortrait(sample);
assert.equal(CHARACTER_AGE,24);
assert.ok(sample[0]<before[0] && sample[3]>before[3]);
assert.equal(sample[0],-sample[3]);
assert.deepEqual(sample.slice(6),before.slice(6));
for (let i=0;i<sample.length;i++) {
  assert.ok(Number.isFinite(sample[i]));
  if (i%3!==0) assert.equal(sample[i],before[i]);
}
const base=kafaKur(), young=yasKonum(CHARACTER_AGE), delta=yasAlan();
assert.equal(base.konum.length,young.length);
assert.ok(young.every(Number.isFinite));
assert.ok(base.ucgen.every(i=>i<young.length/3));
let maxError=0;
for(let i=0;i<young.length;i++) maxError=Math.max(maxError,Math.abs(young[i]-(base.konum[i]+delta[young.length+i])));
assert.ok(maxError<1e-6, `Age delta mismatch: ${maxError}`);
console.log(`Character geometry: ${young.length/3} vertices; ${base.ucgen.length/3} triangles; max CPU/GPU age-delta reconstruction error ${maxError} m.`);
