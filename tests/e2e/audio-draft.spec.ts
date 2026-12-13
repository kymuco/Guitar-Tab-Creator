import {test,expect,type Page} from '@playwright/test';

async function prepare(page:Page,research=false,pitches=[64,67,69]){
  await page.goto('/');
  const before=await (await page.request.get('/api/v1/projects')).json();
  const rate=44100,samples=rate*2,buffer=Buffer.alloc(44+2*samples);
  buffer.write('RIFF',0);buffer.writeUInt32LE(buffer.length-8,4);buffer.write('WAVEfmt ',8);
  buffer.writeUInt32LE(16,16);buffer.writeUInt16LE(1,20);buffer.writeUInt16LE(1,22);
  buffer.writeUInt32LE(rate,24);buffer.writeUInt32LE(rate*2,28);
  buffer.writeUInt16LE(2,32);buffer.writeUInt16LE(16,34);buffer.write('data',36);
  buffer.writeUInt32LE(samples*2,40);
  pitches.forEach((pitch,i)=>{
    const start=Math.round(rate*(.125+.5*i));
    for(let j=0;j<Math.round(rate*.35);j++)buffer.writeInt16LE(Math.round(16000*Math.sin(2*Math.PI*440*2**((pitch-69)/12)*j/rate)),44+2*(start+j));
  });
  await page.getByRole('button',{name:'Создать из записи',exact:true}).click();
  if(research)await page.getByLabel('Сохранять музыкальные свидетельства (эксперимент)',{exact:true}).check();
  await page.getByLabel('Запись WAV', {exact:true}).setInputFiles({name:'recording.wav',mimeType:'audio/wav',buffer});
  await page.getByLabel('Темп (BPM)',{exact:true}).fill('120');
  await page.getByRole('button',{name:'Подготовить черновик',exact:true}).click();
  await expect(page.getByRole('status').filter({hasText:'Черновик готов'})).toBeVisible({timeout:120000});
  expect(await (await page.request.get('/api/v1/projects')).json()).toEqual(before);
  return {before,buffer};
}

test('audio-first preview opens a new project with the exact recording',async({page})=>{
  const {before,buffer}=await prepare(page);
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  const id=after.find((p:{id:string})=>!before.some((b:{id:string})=>b.id===p.id)).id;
  const current=async()=>await (await page.request.get(`/api/v1/projects/${id}`)).json();
  await expect.poll(async()=> (await current()).assets.map((a:{status:string})=>a.status),{timeout:120000}).toEqual(['ready']);
  const project=await current();
  expect(project.assets[0].name).toBe('recording.wav');
  expect(project.assets[0].has_audio).toBe(true);
  const saved=await page.request.get(`/api/v1/projects/${id}/assets/${project.assets[0].id}/file/source`);
  expect(saved.ok()).toBe(true);
  expect(await saved.body()).toEqual(buffer);
  await page.reload();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible();
  expect((await current()).assets).toHaveLength(1);
});

test('attachment failure preserves exactly one new draft and reports recovery',async({page})=>{
  const {before}=await prepare(page);
  await page.route('**/api/v1/projects/*/media',route=>route.fulfill({status:503,contentType:'application/json',body:JSON.stringify({detail:'test attachment unavailable'})}));
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  await expect(page.getByText('Черновик создан, но запись не прикреплена.',{exact:false})).toBeVisible();
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  const id=after.find((p:{id:string})=>!before.some((b:{id:string})=>b.id===p.id)).id;
  expect((await (await page.request.get(`/api/v1/projects/${id}`)).json()).assets).toEqual([]);
});


test('research draft opens the exact server-owned project and original recording',async({page})=>{
  const requests:{method:string;url:string}[]=[];
  page.on('request',request=>requests.push({method:request.method(),url:new URL(request.url()).pathname}));
  const {before,buffer}=await prepare(page,true);
  await expect(page.getByText('В черновике: 3 ноты',{exact:true})).toBeVisible();
  await expect(page.getByText('Исключено наблюдений: 0',{exact:true})).toBeVisible();
  await expect(page.getByText('Некоторые звуки могли не распознаться.',{exact:true})).toBeVisible();
  const response=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().includes('/research/audio-draft/')&&r.url().endsWith('/commit'));
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  const committed=await (await response).json();
  expect(committed.status).toBe('committed');
  const id=committed.project_id;
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  const status=page.getByRole('region',{name:'Исходная запись черновика'});
  await expect(status).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const current=async()=>await (await page.request.get('/api/v1/projects/'+id)).json();
  const state=await current();
  expect(state.draft_evidence.provisional).toBe(true);
  expect(state.assets).toHaveLength(1);
  expect(state.assets[0].status).toBe('ready');
  expect(state.assets[0].draft_original_recording).toBe(true);
  expect(await (await page.request.get('/api/v1/projects/'+id+'/assets/'+state.assets[0].id+'/file/source')).body()).toEqual(buffer);
  expect(requests.filter(r=>r.method==='POST'&&r.url==='/api/v1/projects')).toHaveLength(0);
  expect(requests.filter(r=>r.method==='POST'&&r.url==='/api/v1/projects/'+id+'/media')).toHaveLength(0);
  expect((await (await page.request.get('/api/v1/projects')).json()).length).toBe(before.length+1);
  await page.reload();
  await expect(status).toContainText('Запись готова к прослушиванию',{timeout:120000});
  expect((await current()).assets).toHaveLength(1);
});

test('research draft reconciles a lost commit response without a second publication',async({page})=>{
  const {before}=await prepare(page,true);
  let committedId='';
  let attempts=0;
  await page.route('**/api/v1/research/audio-draft/*/commit',async route=>{
    attempts++;
    const response=await route.fetch();
    const result=await response.json();
    expect(result.status).toBe('committed');
    committedId=result.project_id;
    await route.abort('failed');
  });
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  await expect(page.getByRole('region',{name:'Исходная запись черновика'})).toContainText('Запись готова к прослушиванию',{timeout:120000});
  expect(attempts).toBe(1);
  expect(committedId).not.toBe('');
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  expect(after.filter((p:{id:string})=>!before.some((b:{id:string})=>b.id===p.id)).map((p:{id:string})=>p.id)).toEqual([committedId]);
});

test('research draft remains editable after media request failure and retries the saved source',async({page})=>{
  const {before,buffer}=await prepare(page,true);
  const pattern='**/api/v1/projects/*/research/original-media';
  await page.route(pattern,route=>route.request().method()==='POST'
    ?route.fulfill({status:503,contentType:'application/json',body:JSON.stringify({detail:'test original media unavailable'})})
    :route.continue());
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  const status=page.getByRole('region',{name:'Исходная запись черновика'});
  await expect(status).toContainText('Проект сохранён');
  const retry=status.getByRole('button',{name:'Подготовить сохранённую запись',exact:true});
  await expect(retry).toBeEnabled();
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
  const id=after.find((p:{id:string})=>!before.some((b:{id:string})=>b.id===p.id)).id;
  const current=async()=>await (await page.request.get('/api/v1/projects/'+id)).json();
  expect((await current()).assets).toEqual([]);
  await page.unroute(pattern);
  await retry.click();
  await expect(status).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const state=await current();
  expect(state.assets).toHaveLength(1);
  expect(await (await page.request.get('/api/v1/projects/'+id+'/assets/'+state.assets[0].id+'/file/source')).body()).toEqual(buffer);
  expect((await (await page.request.get('/api/v1/projects')).json()).length).toBe(before.length+1);
});


async function openResearchForReview(page:Page,pitches=[64,67,69]){
  const {buffer}=await prepare(page,true,pitches);
  const response=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().includes('/research/audio-draft/')&&r.url().endsWith('/commit'));
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  const {project_id:id}=await (await response).json();
  expect(typeof id).toBe('string');
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  return {id,buffer};
}

const reviewPath=(id:string)=>'/api/v1/projects/'+id+'/research/initial-review';
const reviewFixture=[
  {source_id:'fixture-a',onset_us:625000,offset_us:800000,measured_midi:67,measured_alternatives:[66],disposition:'excluded',reasons:['attack_collision'],retained_source_id:'fixture-b'},
  {source_id:'fixture-b',onset_us:1125000,offset_us:1400000,measured_midi:69,measured_alternatives:[],disposition:'retained',reasons:['duration_shortened'],retained_source_id:null},
];

// Presentation-only observations. The source recording, project, alignment,
// media readiness and seek controls are real. This is not a recognizer test.
async function installReviewFixture(page:Page,id:string){
  await page.route('**'+reviewPath(id)+'*',route=>{
    const query=new URL(route.request().url()).searchParams;
    const offset=Number(query.get('offset')||0),limit=Number(query.get('limit')||50);
    const end=offset+limit;
    return route.fulfill({json:{status:'available',scope:'initial_draft',provisional:true,write_authority:false,
      observations:4,retained:3,excluded:1,review_items:2,offset,next_offset:end<2?end:null,items:reviewFixture.slice(offset,end)}});
  });
}

async function openInitialReview(page:Page){
  await page.getByRole('button',{name:'Наблюдения исходного черновика',exact:true}).click({timeout:10000});
  return page.getByRole('region',{name:'Проверка исходного черновика',exact:true});
}

test('initial review reads real historical evidence without changing project',async({page})=>{
  const {id}=await openResearchForReview(page);
  await expect(page.getByRole('region',{name:'Исходная запись черновика'})).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const url='/api/v1/projects/'+id;
  const initial=await (await page.request.get(url)).json();
  const response=await page.request.get(reviewPath(id));
  expect(response.ok()).toBe(true);
  const evidence=await response.json();
  expect(evidence.status).toBe('available');
  expect(evidence.observations).toBe(3);
  expect(evidence.retained).toBe(3);
  expect(evidence.excluded).toBe(0);
  const review=await openInitialReview(page);
  await expect(review).toContainText('Наблюдений: 3');
  await expect(review).toContainText('К проверке: '+evidence.review_items);
  await expect(review).toContainText('Отсутствие замечаний не подтверждает точность табулатуры.');
  expect(await (await page.request.get(url)).json()).toEqual(initial);
});

test('initial review seeks exact original recording time after alignment without selecting or editing a note',async({page})=>{
  const {id}=await openResearchForReview(page);
  await expect(page.getByRole('region',{name:'Исходная запись черновика'})).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const url='/api/v1/projects/'+id;
  const state=await (await page.request.get(url)).json();
  const asset=state.assets[0];
  const changed=await page.request.post(url+'/commands',{
    headers:{Origin:new URL(page.url()).origin},
    data:{kind:'asset_alignment',expected_revision:state.revision,idempotency_key:'a7-alignment-'+id,payload:{id:asset.id,offset_us:250000,scale:1.2}},
  });
  expect(changed.ok(),`alignment command: ${changed.status()} ${await changed.text()}`).toBe(true);
  const aligned=await changed.json();
  const alignedAsset=aligned.assets.find((a:{id:string})=>a.id===asset.id);
  expect(alignedAsset).toMatchObject({offset_us:250000,scale:1.2});
  await installReviewFixture(page,id);
  await page.reload();
  await expect(page.getByRole('region',{name:'Исходная запись черновика'})).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const initial=await (await page.request.get(url)).json();
  const fret=page.getByRole('spinbutton',{name:'Лад',exact:true});
  await expect(fret).toBeVisible();
  const selectedFret=await fret.inputValue();
  const review=await openInitialReview(page);
  await expect(review).toContainText('Конфликт атак');
  await expect(review).toContainText('0.625');
  await expect(review).toContainText('Не связано с текущей нотой');
  const seek=review.getByRole('button',{name:'Перейти к наблюдению',exact:true});
  await expect(seek).toBeEnabled();
  await seek.click();
  await expect(page.getByRole('slider',{name:/Звуковая волна/})).toHaveAttribute('aria-valuenow','1');
  await expect.poll(()=>page.locator('audio').evaluate((a:HTMLAudioElement)=>a.currentTime)).toBeCloseTo(.625,2);
  await expect(fret).toHaveValue(selectedFret);
  await review.getByRole('button',{name:'Следующее наблюдение',exact:true}).click();
  await expect(review).toContainText('Сокращённая длительность');
  await seek.click();
  await expect(page.getByRole('slider',{name:/Звуковая волна/})).toHaveAttribute('aria-valuenow','1.6');
  await expect.poll(()=>page.locator('audio').evaluate((a:HTMLAudioElement)=>a.currentTime)).toBeCloseTo(1.125,2);
  expect(await (await page.request.get(url)).json()).toEqual(initial);
});

test('initial review refuses seeking when original media is unavailable and distinguishes damaged evidence',async({page})=>{
  const mediaPattern='**/api/v1/projects/*/research/original-media';
  await page.route(mediaPattern,route=>route.request().method()==='POST'
    ?route.fulfill({status:503,contentType:'application/json',body:JSON.stringify({detail:'test original media unavailable'})})
    :route.continue());
  const {id}=await openResearchForReview(page);
  await installReviewFixture(page,id);
  const review=await openInitialReview(page);
  await expect(review).toContainText('Конфликт атак');
  await expect(review.getByRole('button',{name:'Перейти к наблюдению',exact:true})).toBeDisabled();
  await expect(review).toContainText('Подготовьте исходную запись');
  const url='/api/v1/projects/'+id;
  const initial=await (await page.request.get(url)).json();
  expect(initial.assets).toEqual([]);
  await page.unroute('**'+reviewPath(id)+'*');
  await page.route('**'+reviewPath(id)+'*',route=>route.fulfill({json:{status:'unavailable',scope:'initial_draft',provisional:true,write_authority:false}}));
  await review.getByRole('button',{name:'Обновить наблюдения',exact:true}).click();
  await expect(review).toContainText('Музыкальные свидетельства недоступны');
  await expect(review.getByRole('button',{name:'Перейти к наблюдению',exact:true})).toHaveCount(0);
  await expect(review.getByText('К проверке: 0',{exact:true})).toHaveCount(0);
  expect(await (await page.request.get(url)).json()).toEqual(initial);
});


async function openRealDecisionReview(page:Page){
  // D2 (73.4 Hz) is inside the recognizer's 65–1400 Hz search range
  // but below the lowest standard-tuned guitar string (E2).
  // Keep the other two tones playable. Do not mock source identity.
  const {id}=await openResearchForReview(page,[64,38,69]);
  await expect(page.getByRole('region',{name:'Исходная запись черновика'})).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const url='/api/v1/projects/'+id;
  const evidenceResponse=await page.request.get(reviewPath(id));
  expect(evidenceResponse.ok(),await evidenceResponse.text()).toBe(true);
  const evidence=await evidenceResponse.json();
  expect(evidence.status).toBe('available');
  expect(evidence.items.length,'synthetic low tone must yield a real queued observation').toBeGreaterThan(0);
  const item=evidence.items[0];
  expect(item.disposition).toBe('excluded');
  expect(item.reasons).toContain('unplayable_pitch');
  const initial=await (await page.request.get(url)).json();
  const review=await openInitialReview(page);
  await expect(review).toContainText('Высота вне диапазона инструмента');
  return {id,url,evidence,item,initial,review};
}

test('initial review decisions persist and are reversible without editing the score',async({page})=>{
  const {url,evidence,item,initial,review}=await openRealDecisionReview(page);
  const state=async()=>await (await page.request.get(url)).json();
  const mark=review.getByRole('button',{name:'Отметить проверенным',exact:true});
  const defer=review.getByRole('button',{name:'Отложить проверку',exact:true});
  await expect(review).toContainText('Решение: не отмечено');
  await expect(review).toContainText('Отметка не подтверждает правильность ноты.');
  await expect(mark).toBeEnabled();
  const response=page.waitForResponse(r=>r.url().endsWith(url+'/commands')&&r.request().method()==='POST');
  await mark.click();
  const saved=await response;
  expect(saved.ok(),await saved.text()).toBe(true);
  const command=saved.request().postDataJSON();
  expect(command).toMatchObject({kind:'initial_review_decision',expected_revision:initial.revision,payload:{
    source_id:item.source_id,decision:'reviewed',ledger_sha256:initial.draft_evidence.ledger_sha256,
  }});
  expect(Object.keys(command.payload).sort()).toEqual(['decision','ledger_sha256','source_id']);
  await expect(review).toContainText('Решение: проверено');
  await expect(review).toContainText('Проверено: 1');
  await expect(mark).toBeDisabled();
  const first=await state();
  expect(first.initial_review_decisions).toEqual({schema:'initial-review-decisions-a7.v1',ledger_sha256:initial.draft_evidence.ledger_sha256,items:{[item.source_id]:'reviewed'}});
  expect(first.revision).toBe(initial.revision+1);
  await page.reload();
  await expect(page.getByRole('region',{name:'Исходная запись черновика'})).toContainText('Запись готова к прослушиванию',{timeout:120000});
  const reopened=await openInitialReview(page);
  await expect(reopened).toContainText('Решение: проверено');
  expect(await state()).toEqual(first);
  await defer.click();
  await expect(review).toContainText('Решение: отложено');
  expect((await state()).initial_review_decisions.items).toEqual({[item.source_id]:'deferred'});
  const undo=page.getByRole('button',{name:'Отменить',exact:true});
  const redo=page.getByRole('button',{name:'Повторить',exact:true});
  await undo.click();
  await expect(review).toContainText('Решение: проверено');
  await undo.click();
  await expect(review).toContainText('Решение: не отмечено');
  expect((await state()).initial_review_decisions).toBeUndefined();
  await redo.click();
  await expect(review).toContainText('Решение: проверено');
  await redo.click();
  await expect(review).toContainText('Решение: отложено');
  const final=await state();
  const {revision:_,can_undo:__,can_redo:___,initial_review_decisions:____,...actual}=final;
  const {revision:_a,can_undo:_b,can_redo:_c,...expected}=initial;
  expect(actual).toEqual(expected);
  expect(await (await page.request.get(reviewPath(initial.id))).json()).toEqual(evidence);
});

test('initial review decision rejects stale revision and does not optimistically mark',async({page})=>{
  const {url,item,initial,review}=await openRealDecisionReview(page);
  const mark=review.getByRole('button',{name:'Отметить проверенным',exact:true});
  await expect(mark).toBeEnabled();
  const external=await page.request.post(url+'/commands',{
    headers:{Origin:new URL(page.url()).origin},
    data:{kind:'name',expected_revision:initial.revision,idempotency_key:'a7-review-external-'+initial.id,payload:{name:'Проверка конфликта ревизий'}},
  });
  expect(external.ok(),await external.text()).toBe(true);
  const changed=await external.json();
  const failed=page.waitForResponse(r=>r.url().endsWith(url+'/commands')&&r.request().method()==='POST');
  await mark.click();
  expect((await failed).status()).toBe(409);
  await expect(review).toContainText('Решение: не отмечено');
  await expect(page.getByText('Проект изменился в другом окне. Обновите его перед повторной правкой',{exact:false})).toBeVisible();
  expect(await (await page.request.get(url)).json()).toEqual(changed);
  // Explicit retry only after the refreshed revision; never retry silently.
  await expect(mark).toBeEnabled();
  await mark.click();
  await expect(review).toContainText('Решение: проверено');
  const final=await (await page.request.get(url)).json();
  expect(final.revision).toBe(changed.revision+1);
  expect(final.initial_review_decisions.items).toEqual({[item.source_id]:'reviewed'});
  expect(final.score).toEqual(initial.score);
  expect(final.draft_evidence).toEqual(initial.draft_evidence);
});
