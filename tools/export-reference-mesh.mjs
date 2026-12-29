// Head coordinates in millimetres, with named points/curves and topology.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { kafaKur, yasKonum } from '../src/kafes/kafa.ts';
import { setImageReferenceEnabled } from '../src/character/image-reference.ts';
const out=process.argv[2];
if(!out) throw new Error('Usage: node tools/export-reference-mesh.mjs OUTPUT_DIR');
mkdirSync(out,{recursive:true});
if(process.argv.includes('--v2-baseline'))setImageReferenceEnabled(false);
const b=kafaKur(), p=yasKonum(24);
writeFileSync(join(out,'vertices.f32'),Buffer.from(p.buffer,p.byteOffset,p.byteLength));
writeFileSync(join(out,'triangles.u32'),Buffer.from(b.ucgen.buffer,b.ucgen.byteOffset,b.ucgen.byteLength));
writeFileSync(join(out,'regions.u8'),Buffer.from(b.bolge.buffer,b.bolge.byteOffset,b.bolge.byteLength));
const points=Object.fromEntries(Object.entries(b.nokta).map(([n,i])=>[n,Array.from(p.slice(i*3,i*3+3),v=>v*1000)]));
const curves=Object.fromEntries(Object.entries(b.egri).map(([n,ids])=>[n,Array.from(ids)]));
writeFileSync(join(out,'mesh.json'),JSON.stringify({points,curves,indices:b.nokta,vertexCount:p.length/3,triangleCount:b.ucgen.length/3},null,2));
