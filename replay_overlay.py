"""Zones and C4 overlay used by the three current replay models."""

def add_tactical_overlay(html):
    """Extend only the tactical HTML payload; the original replay file stays intact."""
    style = """
    .tacticalZones{position:absolute;pointer-events:none;z-index:1}.tacticalZones polygon{fill:#bd9dff;fill-opacity:.055;stroke:#d4c0ff;stroke-width:1.5;stroke-opacity:.55}.tacticalZones text{fill:#e0d2ff;font:11px Arial;paint-order:stroke;stroke:#111827;stroke-width:3px}
    .tacticalC4{position:absolute;transform:translate(-50%,-50%);border:2px solid #ffd263;background:#171826;color:#ffd263;border-radius:5px;padding:3px 5px;font:800 10px Arial;white-space:nowrap;z-index:5}.tacticalC4.observation{border-style:dashed;opacity:.8}.tacticalLegend{position:absolute;left:12px;top:10px;z-index:4;max-width:85%;padding:6px 8px;background:#111827e8;border:1px solid #635780;border-radius:5px;color:#dfd0ff;font:10px Arial}
    """
    html = html.replace("</style>", style + "</style>", 1)
    html = html.replace('<div class="stage" id="stage">',
                        '<svg id="tacticalZones" class="tacticalZones" viewBox="0 0 1024 1024"></svg><div id="tacticalLegend" class="tacticalLegend"></div><div class="stage" id="stage">', 1)
    html = html.replace("if(p.bomb&&!planted)", "if(p.bomb&&!planted&&!replay.tactical_context)", 1)
    drawing = """
  if(replay.tactical_context&&f.tactical){
    const overlay=$('tacticalZones');overlay.style.left=xpad+'px';overlay.style.top=ypad+'px';overlay.style.width=mapSize+'px';overlay.style.height=mapSize+'px';
    if(!overlay.childNodes.length){for(const zone of replay.tactical_zones.zones){const pg=document.createElementNS('http://www.w3.org/2000/svg','polygon');pg.setAttribute('points',zone.polygon.map(p=>p.join(',')).join(' '));const tt=document.createElementNS('http://www.w3.org/2000/svg','title');tt.textContent=zone.label;pg.appendChild(tt);overlay.appendChild(pg);const tx=document.createElementNS('http://www.w3.org/2000/svg','text');tx.setAttribute('x',zone.polygon.reduce((s,p)=>s+p[0],0)/zone.polygon.length);tx.setAttribute('y',zone.polygon.reduce((s,p)=>s+p[1],0)/zone.polygon.length);tx.setAttribute('text-anchor','middle');tx.textContent=zone.name;overlay.appendChild(tx)}}
    const c4=f.tactical.c4;let point=null,label='C4: неизвестно',approx=false;
    if(c4.conflict){label='C4: противоречивые наблюдения'}else if(c4.plant){label=c4.plant.position_known?'C4: наблюдавшаяся установка':'C4: установлена · координаты неизвестны';if(c4.plant.position_known)point=c4.plant}else if(c4.carrier_id&&Number.isFinite(c4.carrier_x)&&Number.isFinite(c4.carrier_y)){point={x:c4.carrier_x,y:c4.carrier_y};label='C4: носитель подтверждён инвентарём'}else if(c4.drop_observation){approx=true;label='C4: последний наблюдавшийся сброс ('+Math.round(c4.drop_observation.age_seconds)+' с назад)'+(c4.drop_observation.position_known?'':' · координаты неизвестны');if(c4.drop_observation.position_known)point=c4.drop_observation}
    $('tacticalLegend').textContent='ПРИБЛИЗИТЕЛЬНЫЕ 2D-ЗОНЫ · '+(ended?'раунд завершён':label);if(!ended)$('bombState').textContent=label;
    if(point&&!ended){const pin=document.createElement('div');pin.className='tacticalC4'+(approx?' observation':'');pin.style.left=(xpad+point.x/1024*mapSize)+'px';pin.style.top=(ypad+point.y/1024*mapSize)+'px';pin.textContent=approx?'C4 · ПОСЛЕДНИЙ СБРОС':'C4';pin.title=label+(approx?' · приближённое прошлое наблюдение, не текущая позиция':'');stage.appendChild(pin)}
  }
    """
    return html.replace("  $('winner').textContent=", drawing + "  $('winner').textContent=", 1)
