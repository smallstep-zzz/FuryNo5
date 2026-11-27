(() => {
  const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const conn = window.InspectorConnection = {server: new URLSearchParams(location.search).get('server') || sessionStorage.inspectorServer || '', snapshot:null, session:null, point:null};
  const bar = document.createElement('div');
  bar.className = 'inspector-bridge';
  bar.innerHTML = '<div class="server-control"><label>실행 서버 <select id="serverPicker" aria-label="실행 서버"></select></label><a href="/servers">서버 관리</a><span id="connectionStatus">연결 준비</span></div><div class="point-control"><span id="viewReceipt">화면 문맥 준비 중</span><input id="pointNote" maxlength="300" aria-label="지적할 내용" placeholder="이 구간에서 지적할 내용 (선택)"><button id="pinPoint">지적한 부분 고정</button><button id="copyPoint" hidden>참조 복사</button><span id="pointReceipt"></span></div>';
  document.querySelector('header')?.after(bar);
  const byId = id => document.getElementById(id);
  async function raw(path, body) {
    const response = await fetch(path, body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : {});
    const value = await response.json();
    if (!response.ok) throw Error(value.error || response.status);
    return value;
  }
  conn.raw = raw;
  function status(text, error=false) { byId('connectionStatus').textContent=text; byId('connectionStatus').classList.toggle('error',error); }
  async function refreshServers() {
    const data = await raw('/api/servers');
    conn.servers = data.servers;
    if (!conn.server || !data.servers.some(s=>s.id===conn.server)) conn.server=data.selected;
    byId('serverPicker').innerHTML=data.servers.map(s=>`<option value="${escape(s.id)}">${escape(s.name)} · ${s.port}</option>`).join('');
    byId('serverPicker').value=conn.server;
    const selected=data.servers.find(s=>s.id===conn.server);if(byId('host'))byId('host').textContent='● RNGD · '+(selected?.health?.host||selected?.name||'');
    status(selected?.credential.renewal_required?'인증 갱신 필요':selected?.status==='connected'?'SSH 연결됨':selected?.status==='error'?selected.error_code:'선택 서버 연결 대기',selected?.status==='error');
    return data;
  }
  conn.ready=refreshServers().catch(()=>{bar.querySelector('.server-control').hidden=true;conn.server='';});
  conn.request=async(path,body)=>{
    await conn.ready;
    const server=conn.server;
    const url=new URL(path,location.origin);
    if(server)url.searchParams.set('server',server);
    const value=await raw(url.pathname+url.search,body);
    if(server!==conn.server)throw Error('서버가 바뀌었습니다. 새 서버의 결과를 확인하세요.');
    if(url.pathname==='/api/select'){
      conn.snapshot=value;conn.session=body.session;
      byId('viewReceipt').textContent='FHA 아직 미조회';
      byId('viewReceipt').classList.remove('confirmed');
    }
    if(url.pathname==='/api/models'&&server)refreshServers().catch(()=>{});
    return value;
  };
  byId('serverPicker').onchange=async()=>{
    const previous=conn.server,id=byId('serverPicker').value;
    status('SSH 연결·모델 목록 준비 중');
    byId('serverPicker').disabled=true;
    try{
      await raw('/api/servers/connect',{id});conn.server=id;sessionStorage.inspectorServer=id;
      conn.snapshot=null;conn.session=null;conn.point=null;highlight={};byId('viewReceipt').textContent='화면 문맥 준비 중';byId('viewReceipt').classList.remove('confirmed');byId('pointReceipt').textContent='';byId('copyPoint').hidden=true;
      const url=new URL(location.href);url.searchParams.set('server',id);
      for(const key of ['model','component','entry','step'])url.searchParams.delete(key);
      history.replaceState(null,'',url);
      await refreshServers();await window.InspectorView?.serverChanged();
    }catch(error){conn.server=previous;byId('serverPicker').value=previous;status(error.message,true);}
    finally{byId('serverPicker').disabled=false;}
  };
  let highlight={};
  document.addEventListener('selectionchange',()=>{
    const selection=getSelection();
    if(!selection?.rangeCount||selection.isCollapsed)return;
    const range=selection.getRangeAt(0),node=range.commonAncestorContainer;
    const element=node.nodeType===Node.ELEMENT_NODE?node:node.parentElement;
    const panel=element?.closest('#graph,#detailBody,#region,#stats,#candidates,#modules');
    if(!panel)return;
    highlight={_rev:conn.snapshot?.rev,panel:panel.id,field:element.id||element.closest('[data-step]')?.dataset.step||'',quote:selection.toString().slice(0,300)};
    const source=element.closest('[data-inspector-source="tcl"]');
    if(source&&source.contains(range.startContainer)&&source.contains(range.endContainer)){
      const before=range.cloneRange();before.selectNodeContents(source);before.setEnd(range.startContainer,range.startOffset);
      const start=before.toString().split('\n').length;
      highlight.lines=[start,start+selection.toString().split('\n').length-1];
    }
  });
  byId('pinPoint').onclick=async()=>{
    const button=byId('pinPoint');button.disabled=true;
    try{
      await window.InspectorView?.sync();
      if(!conn.snapshot)throw Error('먼저 모델과 구간을 선택하세요.');
      const {_rev,lines,...focus}=highlight;if(_rev&&_rev!==conn.snapshot.rev)throw Error('구간이 변경되었습니다. 지적할 텍스트를 다시 선택하세요.');
      conn.point=await conn.request('/api/points',{session:conn.session,rev:conn.snapshot.rev,focus,lines,note:byId('pointNote').value});
      byId('copyPoint').hidden=false;
      byId('pointReceipt').textContent=conn.point.ref+' · FHA 조회 대기';
      highlight={};
    }catch(error){byId('pointReceipt').textContent=error.message;}
    finally{button.disabled=false;}
  };
  byId('copyPoint').onclick=async()=>{
    if(!conn.point)return;
    const text=`from tplmachine.inspector.client import inspect_point\ninspect_point(${JSON.stringify(conn.point.ref)})`;
    try{await navigator.clipboard.writeText(text);byId('pointReceipt').textContent=conn.point.ref+' · 호출 코드 복사됨';}
    catch{byId('pointReceipt').textContent=text;}
  };
  async function receipts(){
    try{
      if(conn.session&&conn.snapshot){
        const receipt=await conn.request('/api/view/receipt?session='+encodeURIComponent(conn.session));
        const matched=receipt.matched&&receipt.rev===conn.snapshot.rev;
        byId('viewReceipt').textContent=matched?`${receipt.consumer} 조회 확인 · 서버 ${receipt.target.server} / Step ${receipt.target.step??'전체'}`:'FHA 아직 미조회';
        byId('viewReceipt').classList.toggle('confirmed',!!matched);
      }
      if(conn.point){
        const receipt=await conn.request('/api/points/'+encodeURIComponent(conn.point.ref)+'/receipt');
        if(receipt.matched)byId('pointReceipt').textContent=`${receipt.consumer} 대상 일치 확인 · ${conn.point.ref}`;
      }
    }catch{}
    setTimeout(receipts,2000);
  }
  receipts();
  document.addEventListener('click',event=>{
    const link=event.target.closest('a[href]');
    if(!link||!conn.server)return;
    const href=link.getAttribute('href');
    if(href.startsWith('/')&&!href.startsWith('//')&&!href.startsWith('/servers')){
      const url=new URL(href,location.origin);if(!url.searchParams.has('server'))url.searchParams.set('server',conn.server);link.href=url.href;
    }
  },true);
})();
