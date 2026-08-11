const state={recording:null,configuration:null,currentTime:0,timer:null,selectedSegment:null};
const $=(selector)=>document.querySelector(selector);
const $$=(selector)=>Array.from(document.querySelectorAll(selector));

function esc(value){
  return String(value).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;");
}
function time(seconds){
  const safe=Math.max(0,Math.round(Number(seconds)||0));
  return String(Math.floor(safe/60)).padStart(2,"0")+":"+String(safe%60).padStart(2,"0");
}
function speakerName(value){return value==="SPEAKER_00"?"Agent":value==="SPEAKER_01"?"Customer":value}
function speakerClass(value){return value==="SPEAKER_00"?"a":"b"}
function toast(message){
  const element=$("#toast");element.textContent=message;element.classList.add("visible");
  window.clearTimeout(toast.timeout);toast.timeout=window.setTimeout(()=>element.classList.remove("visible"),2600);
}
async function api(path,options){
  const response=await fetch(path,options||{});
  if(!response.ok){
    let message="Request failed ("+response.status+")";
    try{const payload=await response.json();message=payload.detail||message}catch{}
    throw new Error(message);
  }
  return response.json();
}
function render(recording){
  state.recording=recording;
  const result=recording.result;
  if(!result){$("#pipeline-label").textContent=recording.status==="failed"?"Analysis failed":"Processing audio";return}
  document.title=recording.original_filename+" - VoiceDesk";
  $("#breadcrumb-file").textContent=recording.original_filename;
  $("#audio-title").textContent=recording.original_filename;
  $("#pipeline-label").textContent="Analysis complete";
  $("#language").textContent=result.language==="pl"?"Polish":result.language.toUpperCase();
  $("#processed-model").textContent=result.model_name.replace("faster-whisper/","Whisper ");
  $("#metric-duration").textContent=time(result.duration_seconds);
  $("#metric-speakers").textContent=result.speakers.length;
  $("#metric-confidence").textContent=Math.round(result.average_confidence*100)+"%";
  $("#metric-issues").textContent=result.issues.length;
  $("#issue-count").textContent=result.issues.length;
  $("#total-time").textContent=time(result.duration_seconds);
  $("#model-asr").textContent=result.model_name;
  $("#model-diarization").textContent=result.diarization_model.split("/").pop();
  renderWaveform(result);renderTranscript(result.segments);renderIssues(result.issues);renderSpeakers(result.speakers);
}
function renderWaveform(result){
  $("#waveform").innerHTML=result.waveform.map((value,index)=>
    '<span class="wave-bar" data-index="'+index+'" style="height:'+Math.max(8,value*100)+'%"></span>'
  ).join("");
  $("#timeline-markers").innerHTML=result.issues.map((issue)=>
    '<span class="timeline-marker" title="'+esc(issue.message)+'" style="left:'+(issue.start/result.duration_seconds*100)+'%"></span>'
  ).join("");
  $("#speaker-lanes").innerHTML=["SPEAKER_00","SPEAKER_01"].map((speaker)=>{
    const turns=result.segments.filter((segment)=>segment.speaker===speaker).map((segment)=>{
      const left=segment.start/result.duration_seconds*100;
      const width=(segment.end-segment.start)/result.duration_seconds*100;
      return '<span class="speaker-turn '+speakerClass(speaker)+'" style="left:'+left+'%;width:'+width+'%"></span>';
    }).join("");
    return '<div class="speaker-lane" title="'+speakerName(speaker)+'">'+turns+"</div>";
  }).join("");
  setPlayhead(0);
}
function renderTranscript(segments,query){
  const normalized=(query||"").trim().toLocaleLowerCase();
  const filtered=normalized?segments.filter((segment)=>segment.text.toLocaleLowerCase().includes(normalized)):segments;
  $("#transcript-list").innerHTML=filtered.length?filtered.map((segment)=>{
    const selected=state.selectedSegment===segment.id?"selected":"";
    return '<article class="segment '+selected+'" data-segment-id="'+segment.id+'" data-start="'+segment.start+'">'+
      '<div class="segment-meta"><span class="speaker-name"><i class="'+speakerClass(segment.speaker)+'"></i>'+speakerName(segment.speaker)+'</span>'+
      '<span class="segment-time">'+time(segment.start)+" - "+time(segment.end)+'</span>'+
      '<span class="emotion-pill '+esc(segment.emotion)+'">'+esc(segment.emotion)+'</span></div>'+
      '<div class="segment-body"><p>'+esc(segment.text)+'</p><div class="confidence-line">'+
      '<span>ASR '+Math.round(segment.transcription_confidence*100)+'%</span><span class="confidence-track"><span style="width:'+
      segment.transcription_confidence*100+'%"></span></span><span>emotion '+Math.round(segment.emotion_confidence*100)+'%</span></div></div></article>';
  }).join(""):'<div class="empty-state">No transcript fragments match this search.</div>';
  $$(".segment").forEach((element)=>element.addEventListener("click",()=>{
    state.selectedSegment=element.dataset.segmentId;setPlayhead(Number(element.dataset.start));
    renderTranscript(state.recording.result.segments,$("#transcript-search").value);
  }));
}
function renderIssues(issues){
  const icon='<svg viewBox="0 0 24 24"><path d="M11 7h2v7h-2V7Zm0 9h2v2h-2v-2Zm1-14L1 21h22L12 2Z"/></svg>';
  $("#issues-list").innerHTML=issues.length?issues.map((issue)=>
    '<div class="issue"><span class="issue-icon '+issue.severity+'">'+icon+'</span><div><strong>'+
    esc(issue.category.replace(/-/g," "))+'</strong><p>'+esc(issue.message)+'</p></div><button data-issue-start="'+
    issue.start+'">'+time(issue.start)+"</button></div>"
  ).join(""):'<div class="empty-state">No moments require review.</div>';
  $$("[data-issue-start]").forEach((button)=>button.addEventListener("click",()=>setPlayhead(Number(button.dataset.issueStart))));
}
function renderSpeakers(speakers){
  $("#speaker-summary").innerHTML=speakers.map((speaker)=>{
    const role=speakerName(speaker.speaker),colour=speakerClass(speaker.speaker),share=Math.min(100,speaker.share*100);
    const dot=colour==="a"?"var(--blue)":"var(--violet)";
    return '<div class="speaker-summary-row"><div class="speaker-summary-top"><span class="speaker-summary-name">'+
      '<i style="background:'+dot+'"></i>'+role+'</span><span class="speaker-summary-value">'+Math.round(share)+"% · "+time(speaker.talk_seconds)+
      '</span></div><div class="speaker-track"><span class="'+colour+'" style="width:'+share+'%"></span></div>'+
      '<div class="speaker-detail"><span>'+speaker.segment_count+" turns</span><span>mostly "+esc(speaker.dominant_emotion)+"</span></div></div>";
  }).join("");
}
function setPlayhead(seconds){
  const duration=state.recording&&state.recording.result?state.recording.result.duration_seconds:1;
  state.currentTime=Math.max(0,Math.min(seconds,duration));
  const percentage=state.currentTime/duration*100;
  $("#playhead").style.left=percentage+"%";$("#current-time").textContent=time(state.currentTime);
  const bars=$$(".wave-bar");bars.forEach((bar,index)=>bar.classList.toggle("played",index/bars.length<=state.currentTime/duration));
}
function togglePlayback(){
  const button=$("#play-button");
  if(state.timer){window.clearInterval(state.timer);state.timer=null;button.classList.remove("playing");return}
  button.classList.add("playing");
  state.timer=window.setInterval(()=>{
    const duration=state.recording&&state.recording.result?state.recording.result.duration_seconds:0;
    if(state.currentTime>=duration){setPlayhead(0);togglePlayback();return}
    setPlayhead(state.currentTime+.5);
  },500);
}
async function loadDemo(){
  try{$("#pipeline-label").textContent="Loading sample";render(await api("/api/recordings/demo",{method:"POST"}));toast("Sample conversation loaded")}
  catch(error){toast(error.message)}
}
async function loadConfiguration(){
  try{
    const config=await api("/api/configuration");state.configuration=config;
    $("#runtime-mode").textContent=config.mode==="local-ai"?"Local AI pipeline":"Demo pipeline";
    $("#runtime-model").textContent="Whisper "+config.whisper_model+(config.gpu_available?" · CUDA":"");
    $("#model-emotion").textContent=config.emotion_model.split("/").pop();$("#analysis-mode").value=config.mode;
  }catch{$("#runtime-mode").textContent="API unavailable"}
}
async function poll(recordingId){
  for(let attempt=0;attempt<180;attempt+=1){
    const recording=await api("/api/recordings/"+recordingId);
    if(recording.status==="completed")return recording;
    if(recording.status==="failed")throw new Error(recording.error_message||"Analysis failed");
    $("#pipeline-label").textContent=recording.status==="processing"?"Running AI models":"Queued";
    await new Promise((resolve)=>window.setTimeout(resolve,1000));
  }
  throw new Error("Analysis did not finish within three minutes");
}
async function submitUpload(event){
  event.preventDefault();const file=$("#audio-file").files[0];if(!file)return;
  const button=$("#submit-upload-button");button.disabled=true;button.textContent="Uploading...";
  try{
    const data=new FormData();data.append("file",file);data.append("mode",$("#analysis-mode").value);
    const queued=await api("/api/recordings",{method:"POST",body:data});$("#upload-dialog").close();toast("Recording uploaded. Analysis started.");
    render(await poll(queued.id));toast("Analysis completed");
  }catch(error){toast(error.message)}
  finally{button.disabled=false;button.textContent="Analyse recording"}
}
function setupUpload(){
  const dialog=$("#upload-dialog");$("#open-upload-button").addEventListener("click",()=>dialog.showModal());
  $("#close-upload-button").addEventListener("click",()=>dialog.close());$("#cancel-upload-button").addEventListener("click",()=>dialog.close());
  $("#upload-form").addEventListener("submit",submitUpload);const input=$("#audio-file");
  input.addEventListener("change",()=>{if(!input.files[0])return;$("#drop-title").textContent=input.files[0].name;$("#drop-subtitle").textContent=(input.files[0].size/1024/1024).toFixed(2)+" MB"});
  const zone=$("#drop-zone");["dragenter","dragover"].forEach((name)=>zone.addEventListener(name,(event)=>{event.preventDefault();zone.classList.add("dragging")}));
  ["dragleave","drop"].forEach((name)=>zone.addEventListener(name,()=>zone.classList.remove("dragging")));
}
function setupEvents(){
  $("#load-demo-button").addEventListener("click",loadDemo);$("#play-button").addEventListener("click",togglePlayback);
  $("#transcript-search").addEventListener("input",(event)=>renderTranscript(state.recording.result.segments,event.target.value));
  $("#copy-transcript").addEventListener("click",async()=>{await navigator.clipboard.writeText(state.recording&&state.recording.result?state.recording.result.transcript:"");toast("Transcript copied")});
  $$(".nav-item").forEach((button)=>button.addEventListener("click",()=>{$$(".nav-item").forEach((item)=>item.classList.remove("active"));button.classList.add("active");const target=document.getElementById(button.dataset.target);if(target)target.scrollIntoView({behavior:"smooth",block:"start"})}));
  setupUpload();
}
async function initialize(){setupEvents();await loadConfiguration();await loadDemo()}
initialize();
