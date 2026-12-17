import {createElement,Activity,Play,Pause,StepForward,RotateCcw,Network,Boxes,Database,ChartNoAxesCombined,Cpu,ScanSearch,GraduationCap,FlaskConical,Archive,PackageOpen,Settings,PanelLeft,Sun,Moon,Search,Upload,Download,Plus,Minus,Maximize,Minimize,ChevronDown,FolderOpen,Check,Microscope,Save,Radio,SlidersHorizontal,ArrowUp,ArrowDown,ArrowLeft,ArrowRight,Workflow,Grid3X3,SquareTerminal,Expand,Focus,FileCode,BookOpen,Copy,Layers,Clock,History,HardDrive,X,Command,Box,Waypoints,Compass,Trash2,RefreshCw,FileText,CircleHelp,ShieldCheck,ChartSpline} from 'lucide'
const glyphs={Activity,Play,Pause,StepForward,RotateCcw,Network,Boxes,Database,ChartNoAxesCombined,Cpu,ScanSearch,GraduationCap,FlaskConical,Archive,PackageOpen,Settings,PanelLeft,Sun,Moon,Search,Upload,Download,Plus,Minus,Maximize,Minimize,ChevronDown,FolderOpen,Check,Microscope,Save,Radio,SlidersHorizontal,ArrowUp,ArrowDown,ArrowLeft,ArrowRight,Workflow,Grid3X3,SquareTerminal,Expand,Focus,FileCode,BookOpen,Copy,Layers,Clock,History,HardDrive,X,Command,Box,Waypoints,Compass,Trash2,RefreshCw,FileText,CircleHelp,ShieldCheck,ChartSpline}
export const $=id=>document.getElementById(id)
export const esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;')
export const icon=(name,size=16)=>createElement(glyphs[name],{'stroke-width':1.75,width:size,height:size,'aria-hidden':'true'}).outerHTML
export const button=(id,title,glyph,style='',label=title)=>`<button type="button" class="${style}" id="${id}" title="${esc(label)}" aria-label="${esc(label)}">${glyph?icon(glyph):''}${esc(title)}</button>`
export const options=(arr,v)=>arr.map((a,i)=>{let [key,label]=Array.isArray(a)?a:[i,a];return `<option value="${esc(key)}" ${String(key)===String(v)?'selected':''}>${esc(label)}</option>`}).join('')
export const sel=(id,label,arr,v)=>`<label>${esc(label)}<select id="${id}" aria-label="${esc(label||id)}">${options(arr,v)}</select></label>`
export const num=(id,label,v,min=0,max=1e9,step=1)=>`<label>${esc(label)}<input type="number" id="${id}" min="${min}" max="${max}" value="${esc(v)}" step="${step}"></label>`
export const toggle=(id,label,checked=false)=>`<label class="toggle"><input type="checkbox" id="${id}" ${checked?'checked':''}>${esc(label)}</label>`
export const panel=(title,body,tools='',cls='')=>`<section class="panel ${cls}"><header><h2>${title}</h2><div class="tools">${tools}</div></header><div class="body">${body}</div></section>`
export const tools=(...a)=>'<div class="tools">'+a.join('')+'</div>'
export const fields=(...a)=>'<div class="fields">'+a.join('')+'</div>'
export const note=s=>'<p>'+esc(s)+'</p>'
export const cell=(a,b)=>`<div class="pair"><span>${esc(a)}</span><strong>${esc(b)}</strong></div>`
export const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>'<th>'+esc(h)+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`
export const json=v=>JSON.stringify(v,null,2)
export const raw=(v,label='View raw data')=>`<details><summary>${esc(label)}</summary><pre>${esc(json(v))}</pre></details>`
export const fmt=v=>v==null?'—':Number(v).toLocaleString('en-US',{maximumFractionDigits:3})
export const pct=v=>fmt(v*100)+'%'
export const kib=v=>v>=1048576?(v/1048576).toFixed(2)+' MiB':v>=1024?(v/1024).toFixed(2)+' KiB':v+' B'
export const value=id=>$(id).value
export function number(id){if(!$(id).checkValidity()||!value(id)){ $(id).focus();throw Error('Check '+$(id).parentNode.textContent.trim()) }return +value(id)}
export function download(name,data,type='application/octet-stream'){
 const url=URL.createObjectURL(new Blob([data],{type}))
 const a=document.createElement('a');a.href=url;a.download=name;a.click()
 setTimeout(()=>URL.revokeObjectURL(url),15000)
}
export const bars=(values,ink='var(--teal)')=>{
 const max=Math.max(...values.map(Math.abs),1e-10)
 return `<div class="bars">${values.map((v,i)=>`<div style="height:${Math.max(.5,Math.abs(v)*100/max)}%;background:${ink}" title="${i} · ${fmt(v)}"></div>`).join('')}</div>`
}
let timer
export function notify(msg,error=false){
 clearTimeout(timer);$('toast').hidden=false;$('toast').classList.toggle('error',error);$('toast').textContent=msg
 timer=setTimeout(()=>$('toast').hidden=true,error?8500:3800)
}
export function safe(fn){return async(...args)=>{try{return await fn(...args)}catch(e){console.error(e);notify(e.message,true)}}}
export function on(id,fn,event='click'){if($(id))$(id)['on'+event]=safe(fn)}
