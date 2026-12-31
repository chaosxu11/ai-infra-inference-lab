import fs from 'node:fs'
import {execFileSync} from 'node:child_process'
import path from 'node:path'
import {createRequire} from 'node:module'
import {fileURLToPath, pathToFileURL} from 'node:url'
const require=createRequire(import.meta.url)
const {marked}=await import(pathToFileURL(require.resolve('marked')).href)
const dir=fileURLToPath(new URL('..',import.meta.url)),dest=path.join(dir,'AI Infra 六个月成长手册.html')
const file = p=>fs.readFileSync(path.join(dir,p),'utf8').replaceAll('\r','')
const main=file('AI Infra 职业成长规划｜六个月进阶版.md'),guide=file('26周实践手册.md'),lab=file('起步实验/先读我.md')
const block=x=>marked.parse(x.trim(),{gfm:true}).replace(/<a href="(https?:[^"]*)"/g,'<a target="_blank" rel="noopener noreferrer" href="$1"').replace(/href="([^"]+)"/g,(m,link)=>{
 if(link.startsWith('http'))return m
 const file=decodeURIComponent(link).replace(/^\.\.\//,'')
 const chapter=/(?:^|\/)0([1-7])-[^/]+\.md$/.exec(file)
 if(chapter)return 'href="#b'+chapter[1]+'"'
 if(file.includes('成长规划'))return 'href="#plan"'
 if(file.includes('26周实践'))return 'href="#'+(file.split('#')[1]||'map')+'"'
 if(file.includes('推理实验'))return 'href="#runtime"'
 if(file.includes('先读我'))return 'href="#lab"'
 if(file.endsWith('.hpp')||file.endsWith('.py')||file.endsWith('.cpp'))return 'href="#code-'+file.replace(/\W/g,'-')+'"'
 throw Error('unhandled link '+link)
})
const divisions=main.split(/\n(?=## )/)
const lead=block(divisions.shift().split('\n').slice(1).join('\n'))
const shortcuts=['岗位与取舍','十二项能力','六个月路线','学习深度','工程实践','每月验收','面试冲刺','今天开始']
const chapters=divisions.map((s,i)=>{
 let j=0
 const content=block(s).replace(/<h2>(.*?)<\/h2>/,(_,t)=>'<h2 id="p'+(i+1)+'">'+t+'</h2>').replace(/<h3>(.*?)<\/h3>/g,(_,t)=>'<h3 id="s'+(i+1)+'-'+(++j)+'">'+t+'</h3>')
 return {title:shortcuts[i],content}
})
const pad=n=>String(n).padStart(2,'0')
const mnames=["请求与 C++","模型与数值","运行时与 KV","算子与性能","并行与服务","面试冲刺"]
const mapRows=guide.split('\n').filter(line=>line.startsWith('| [W')).map((line,i)=>{
 const parts=line.split('|').slice(1,-1).map(v=>v.trim())
 if(parts.length!==5||parts[0]!=='[W'+pad(i+1)+'](#w'+pad(i+1)+')'||parts.some(s=>!s))throw Error('invalid roadmap '+line)
 return parts.slice(1)
})
if(mapRows.length!==26)throw Error('expected a complete 26-week overview')
const wkData=guide.replace(/^<a id="w\d+"><\/a>\n/gm,'').split(/\n(?=## M\d)/).slice(1)
const upstream=JSON.parse(file('infra_lab/upstream.json'))
const prefixSweep=JSON.parse(file('results/prefix-sweep.json')).data
if(prefixSweep.length!==6||prefixSweep.some((r,i)=>r.pages!==i+3||r.block!==4||r.pages_after_close||r.cases.length!==7||r.cold_tokens!==r.computed_tokens+r.reused_tokens))throw Error('invalid KV sweep')
const traces=JSON.parse(file('results/journey.json')).data
if(traces.length!==7||traces.some(({result:r})=>r.pages_after||!r.trace.length||r.work!==r.trace.reduce((s,t)=>s+t.new,0)))throw Error('invalid decoder traces')
function anchorLink(key){
 const [project,anchor]=key.split('.')
 const p=upstream.projects[project],a=p.anchors[anchor]
 const url='https://github.com/'+p.repo+'/blob/'+p.commit+'/'+a.path+'#L'+a.start+'-L'+a.end
 return {name:p.name, symbol:a.symbol, url}
}
const months=[],weeks=[]
for(const [i,raw] of wkData.entries()){
 const [start,...parts]=raw.split(/\n(?=### W\d)/)
 const lines=start.trim().split(/\n+/)
 const heading=lines.shift().replace(/^## M\d+　/,'').split('　·　')[0]
 const prompt=lines.shift().replaceAll('**','')
 const focus=block(lines.shift()),read=block(lines.shift())
 let list=[]
 for(const w of parts){
    const vals=w.split('\n---')[0].trim().split(/\n+/)
    const title=vals[0].slice(8).trim(),n=Number(vals[0].slice(5,7))
    const fields=['本周任务','推理主线','算子与系统','掌握标准','加深挑战','实战入口']
    if(n!==weeks.length+1||vals.length!==fields.length+1||!title)throw Error('bad weekly row '+vals[0])
    const body=fields.map((key,j)=>{
       const label='**'+key+'**　',line=vals[j+1]
       if(!line.startsWith(label)||!line.slice(label.length).trim())throw Error('missing '+key+' in W'+pad(n))
       return line.slice(label.length)
    })
    const item=upstream.weeks[n-1]
    const oss={...item,...anchorLink(item.ref),links:item.also.map(anchorLink)}
    const suffix='　[源码 · '+oss.name+']('+oss.url+')'
    if(item.week!==n||!body[5].endsWith(suffix))throw Error('week and upstream source disagree '+n)
    const [goal,engine,systems,mastery,challenge]=body.slice(0,5).map(block)
    const task=block(body[5].slice(0,-suffix.length))
    weeks.push({n,title,m:i,grid:mapRows[n-1],goal,engine,systems,mastery,challenge,task,oss})
    list.push(n)
 }
 months.push({title:mnames[i],heading,prompt,focus,read,list})
}
const labParts=lab.split(/\n(?=## )/);const labIntro=labParts.shift().split('\n').slice(2).join('\n')
const labSecs=labParts.map((s,i)=>({title:s.trim().split('\n')[0].slice(3),body:block(s).replace('<h2>','<h2 id="l'+i+'">')}))
const rt=file('起步实验/推理实验.md')
const rtParts=rt.split(/\n(?=## )/),rtIntro=rtParts.shift().split('\n').slice(2).join('\n')
const rtSecs=rtParts.map((s,i)=>({title:s.trim().split('\n')[0].slice(3),body:block(s).replace('<h2>','<h2 id="r'+i+'">')}))
// Keep local learner edits out of the shareable offline book.
function starterFile(name){
 const rel='起步实验/'+name
 if(fs.existsSync(path.join(dir,'.git'))&&['practice.py','practice.hpp'].includes(name)){
   return execFileSync('git',['show','HEAD:'+rel],{cwd:dir,encoding:'utf8'}).replaceAll('\r','')
 }
 return file(rel)
}
const codeFiles=['practice.py','practice.hpp','test.cpp','lab.py','runtime_lab.py','solution/answer.py','solution/answer.hpp'].map(p=>({p,id:'code-'+p.replace(/\W/g,'-'),src:starterFile(p)}))
if(chapters.length!==8||months.length!==6||weeks.length!==26||rtSecs.length!==6||labSecs.length!==6)throw Error([chapters.length,months.length,weeks.length,labSecs.length])
const topics=["工程训练","模型与引擎","算子与性能","并行与服务","面试与交付","实测报告","开源实战"]
const books=topics.map((label,i)=>{
 const key='b'+(i+1)
 const [heading,...parts]=file('docs/0'+(i+1)+'-'+label+'.md').split('\n')
 const sections=[]
 const html=block(parts.join('\n')).replace(/<h2>(.*?)<\/h2>/g,(_,title)=>{
   const id=key+'-h'+(sections.length+1)
   const plain=title.replace(/<[^>]*>/g,'')
   sections.push([id,key==='b7'?plain.replace(/^\d+　/,''):plain,pad(sections.length+1)])
   return '<h2 id="'+id+'">'+title+'</h2>'
 })
 if(!sections.length)throw Error('no headings '+key)
 return {label,key,heading:heading.slice(2).trim(),html,sections}
})
function timingWindow(r){
 const w=r.all.window_ms, inside=r.samples.filter(s=>s.sent<w)
 const valid=inside.filter(s=>s.end!==null&&s.end<w&&s.correct&&s.status==='ok')
 const values=valid.map(s=>{
    const t=s.received
    return [s.bucket,t[0]-s.sent,t.length<2?null:(t.at(-1)-t[0])/(t.length-1)]
 })
 if(values.length!==r.all.correct||values.filter(([,a,b])=>a<=40&&(b===null||b<=12)).length!==r.all.met_slo)throw Error('stale samples')
 return {rate:r.rate,q:r.config.waiting,chunk:r.config.chunk,window:w,sent:{all:inside.length,short:inside.filter(s=>s.bucket==='short').length,long:inside.filter(s=>s.bucket==='long').length},values}
}
const sweeps=JSON.parse(file('results/load.json')).data.map(timingWindow)
const chunks=JSON.parse(file('results/chunks.json')).data.map(timingWindow)
for(const [runs,field,rates,levels,n] of [[sweeps,'q',[40,160,480],[0,8],3],[chunks,'chunk',[40,160],[3,6],4]]){
 if(runs.length!==rates.length*levels.length*n||runs.some(s=>s.window!==1200||(field==='chunk'?s.q!==8:s.chunk!==4)))throw Error('unexpected comparison window')
 for(const rate of rates)for(const value of levels){
   if(runs.filter(s=>s.rate===rate&&s[field]===value).length!==n)throw Error('incomplete timing group')
 }
}
if(weeks.some(w=>!books[6].sections[w.oss.section-1]))throw Error('missing upstream section')
const data={books,traces,sweeps,chunks,prefixSweep,lead,chapters,months,weeks,labIntro:block(labIntro),labSecs,rtIntro:block(rtIntro),rtSecs,codeFiles}
const source = file('tools/reader.html.in').replace('__INTERNAL__',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
fs.writeFileSync(dest,source.trimEnd()+'\n')
console.log('Built',source.length,chapters.length,months.length,weeks.length,labSecs.length,codeFiles.length)
