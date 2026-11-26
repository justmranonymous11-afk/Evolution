import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
type Frame = {channel:number,world:number,tick:bigint,samples:[number,number][]}
function decode(b:Buffer): Frame {
  if(b.length<24||b.toString('ascii',0,4)!=='GNS2'||b[4]!==1||b[5]<1||b[5]>7||b.readUInt16LE(6)!==0)throw Error('header')
  const count=b.readUInt32LE(20)
  if(count>4096||b.length!==24+12*count)throw Error('size')
  const samples:[number,number][]=[]
  for(let p=24;p<b.length;p+=12){const value=b.readDoubleLE(p+4);if(!Number.isFinite(value))throw Error('value');samples.push([b.readUInt32LE(p),value])}
  return {channel:b[5],world:b.readUInt32LE(8),tick:b.readBigUInt64LE(12),samples}
}
function encode(f:Frame){
 const b=Buffer.alloc(24+12*f.samples.length)
 b.write('GNS2');b[4]=1;b[5]=f.channel;b.writeUInt32LE(f.world,8);b.writeBigUInt64LE(f.tick,12);b.writeUInt32LE(f.samples.length,20)
 f.samples.forEach(([id,v],i)=>{b.writeUInt32LE(id,24+12*i);b.writeDoubleLE(v,28+12*i)})
 return b
}
for(const name of ['orbital','empty']){
 const b=readFileSync(new URL(name+'.bin',import.meta.url)),f=decode(b)
 assert.equal(f.tick,name==='orbital'?2n**54n+3n:0n)
 assert.deepEqual(encode(f),b);assert.throws(()=>decode(Buffer.concat([b,Buffer.alloc(1)])))
}
