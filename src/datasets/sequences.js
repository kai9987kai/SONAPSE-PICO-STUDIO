import {integer,check,sha} from '../models/format.js'
export function random(seed){let s=seed>>>0;return ()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}}
export function generated(input,count,seed){
 integer(input,1,4096);integer(count,1,10000);check(input*count<=500000,'Reduce row count')
 const rng=random(seed)
 return Array.from({length:count},()=>Array.from({length:input},()=>Math.fround(rng()*2-1)))
}
export function parseRows(text){
 if(text.trim().startsWith('['))return JSON.parse(text)
 return text.trim().split(/\r?\n/).map(line=>line.split(',').map(s=>s.trim()?Number(s):NaN))
}
export async function dataset(raw,name,normalize=false,segment=32){
 integer(segment,1,10000)
 check(Array.isArray(raw)&&raw.length>0&&raw.length<=10000,'Provide 1–10,000 observation rows')
 const cols=integer(raw[0]?.length,1,4096,'Column count')
 check(cols*raw.length<=500000,'Limit of 500,000 values')
 const rows=raw.map((a,i)=>{
  check(Array.isArray(a)&&a.length===cols&&a.every(x=>typeof x==='number'&&Number.isFinite(Math.fround(x))&&Math.abs(x)<=1e10),'Invalid row '+(i+1)+' · expected '+cols+' finite numbers within ±1e10')
  return a.map(Math.fround)
 })
 const split=[Math.floor(rows.length*.7/segment)*segment,Math.floor(rows.length*.85/segment)*segment]
 const seen=new Map()
 let duplicates=0,leaks=0
 for(const [i,a] of rows.entries()){
  const part=split.filter(x=>i>=x).length,k=a.join(',')
  if(seen.has(k)){duplicates++;if(seen.get(k)!==part)leaks++}
  else seen.set(k,part)
 }
 check(!normalize||split[0]>0,'Not enough training segments to normalize')
 const features=rows[0].map((_,j)=>{
  let sum=0,min=Infinity,max=-Infinity
  for(let i=0;i<rows.length;i++){
   const x=rows[i][j];if(i<split[0])sum+=x
   min=Math.min(min,x);max=Math.max(max,x)
  }
  const mean=sum/(split[0]||1)
  let ss=0
  for(let i=0;i<split[0];i++)ss+=(rows[i][j]-mean)**2
  const sd=Math.sqrt(ss/(split[0]||1))
  if(normalize)for(const row of rows){
   row[j]=Math.fround((row[j]-mean)/(sd||1))
   check(Number.isFinite(row[j]),'Normalization overflows float32 at feature '+j)
  }
  return {min,max,mean,sd}
 })
 const digest=await sha(JSON.stringify({rows,segment,split}))
 return {name:String(name).slice(0,80),cols,rows,normalize,segment,split,features,duplicates,leaks,sha:digest,raw:normalize?raw:undefined}
}
