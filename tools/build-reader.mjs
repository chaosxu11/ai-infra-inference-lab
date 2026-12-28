import fs from 'node:fs'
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
 if(file.includes('26周实践'))return 'href="#w01"'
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
const mnames=["系统基础","模型与数值","引擎主线","算子与性能","并行与服务","面试冲刺"]
const wkData=guide.split(/\n(?=## M\d)/).slice(1)
const upstream=JSON.parse(file('infra_lab/upstream.json'))
const prefixSweep=JSON.parse(file('results/prefix-sweep.json')).data
if(prefixSweep.length!==6||prefixSweep.some((r,i)=>r.pages!==i+3||r.block!==4||r.pages_after_close||r.cases.length!==7||r.cold_tokens!==r.computed_tokens+r.reused_tokens))throw Error('invalid KV sweep')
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
    if(n!==weeks.length+1||vals.length!==8||!title)throw Error('bad weekly row '+vals[0]+', '+n+' '+vals.length)
    const text=vals.slice(1,5).map(x=>block(x.split('**　')[1]||''))
    if(text.some(s=>!s))throw Error('empty week')
    if(!vals[5].startsWith('加到 10 h　') || !vals[6].startsWith('加到 12 h　'))throw Error('wrong budget '+n)
    if(!vals[7].startsWith('**本周交付**　'))throw Error('missing task '+n)
    const item=upstream.weeks[n-1]
    const [project,anchor]=item.ref.split('.')
    const p=upstream.projects[project], a=p.anchors[anchor]
    const url='https://github.com/'+p.repo+'/blob/'+p.commit+'/'+a.path+'#L'+a.start+'-L'+a.end
    const suffix='　[源码 · '+p.name+']('+url+')'
    if(item.week!==n||!vals[7].endsWith(suffix))throw Error('week and upstream source disagree '+n)
    const oss={...item,name:p.name,symbol:a.symbol,url}
    const task=block(vals[7].slice('**本周交付**　'.length,-suffix.length))
    weeks.push({n,title,m:i,text,task,oss,retest:block(vals[5].split('　').slice(1).join('　')),extra:block(vals[6].split('　').slice(1).join('　'))})
    list.push(n)
 }
 months.push({title:mnames[i],heading,prompt,focus,read,list})
}
const labParts=lab.split(/\n(?=## )/);const labIntro=labParts.shift().split('\n').slice(2).join('\n')
const labSecs=labParts.map((s,i)=>({title:s.trim().split('\n')[0].slice(3),body:block(s).replace('<h2>','<h2 id="l'+i+'">')}))
const rt=file('起步实验/推理实验.md')
const rtParts=rt.split(/\n(?=## )/),rtIntro=rtParts.shift().split('\n').slice(2).join('\n')
const rtSecs=rtParts.map((s,i)=>({title:s.trim().split('\n')[0].slice(3),body:block(s).replace('<h2>','<h2 id="r'+i+'">')}))
const codeFiles=['practice.py','practice.hpp','test.cpp','lab.py','runtime_lab.py','solution/answer.py','solution/answer.hpp'].map(p=>({p,id:'code-'+p.replace(/\W/g,'-'),src:file('起步实验/'+p)}))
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
const results=JSON.parse(file('results/load.json')).data
const sweeps=results.map(r=>{
 const w=r.all.window_ms, inside=r.samples.filter(s=>s.sent<w)
 const valid=inside.filter(s=>s.end<w&&s.correct&&s.status==='ok')
 const values=valid.map(s=>{
    const t=s.received
    return [s.bucket,t[0]-s.sent,t.length<2?null:(t.at(-1)-t[0])/(t.length-1)]
 })
 if(values.length!==r.all.correct||values.filter(([,a,b])=>a<=40&&(b===null||b<=12)).length!==r.all.met_slo)throw Error('stale samples')
 return {rate:r.rate,q:r.config.waiting,window:w,sent:{all:inside.length,short:inside.filter(s=>s.bucket==='short').length,long:inside.filter(s=>s.bucket==='long').length},values}
})
if(sweeps.length!==18)throw Error('need 18 benchmark windows')
if(weeks.some(w=>!books[6].sections[w.oss.section-1]))throw Error('missing upstream section')
const data={books,sweeps,prefixSweep,lead,chapters,months,weeks,labIntro:block(labIntro),labSecs,rtIntro:block(rtIntro),rtSecs,codeFiles}
const source = file('tools/reader.html.in').replace('__INTERNAL__',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
fs.writeFileSync(dest,source.trimEnd()+'\n')
console.log('Built',source.length,chapters.length,months.length,weeks.length,labSecs.length,codeFiles.length)
