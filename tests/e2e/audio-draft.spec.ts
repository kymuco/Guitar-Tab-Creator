import {test,expect} from '@playwright/test';

test('audio-first preview creates a project only after explicit opening',async({page})=>{
  await page.goto('/');
  const before=await (await page.request.get('/api/v1/projects')).json();
  const rate=44100,samples=rate*2,buffer=Buffer.alloc(44+2*samples);
  buffer.write('RIFF',0);buffer.writeUInt32LE(buffer.length-8,4);buffer.write('WAVEfmt ',8);
  buffer.writeUInt32LE(16,16);buffer.writeUInt16LE(1,20);buffer.writeUInt16LE(1,22);
  buffer.writeUInt32LE(rate,24);buffer.writeUInt32LE(rate*2,28);
  buffer.writeUInt16LE(2,32);buffer.writeUInt16LE(16,34);buffer.write('data',36);
  buffer.writeUInt32LE(samples*2,40);
  [64,67,69].forEach((pitch,i)=>{
    const start=Math.round(rate*(.125+.5*i));
    for(let j=0;j<Math.round(rate*.35);j++)buffer.writeInt16LE(Math.round(16000*Math.sin(2*Math.PI*440*2**((pitch-69)/12)*j/rate)),44+2*(start+j));
  });
  await page.getByRole('button',{name:'Создать из записи',exact:true}).click();
  await page.getByLabel('Запись WAV', {exact:true}).setInputFiles({name:'recording.wav',mimeType:'audio/wav',buffer});
  await page.getByLabel('Темп (BPM)',{exact:true}).fill('120');
  await page.getByRole('button',{name:'Подготовить черновик',exact:true}).click();
  await expect(page.getByRole('status').filter({hasText:'Черновик готов'})).toBeVisible({timeout:120000});
  expect(await (await page.request.get('/api/v1/projects')).json()).toEqual(before);
  await page.getByRole('button',{name:'Открыть черновик',exact:true}).click();
  await expect(page.getByRole('spinbutton',{name:'Лад',exact:true})).toBeVisible({timeout:120000});
  const after=await (await page.request.get('/api/v1/projects')).json();
  expect(after.length).toBe(before.length+1);
});
