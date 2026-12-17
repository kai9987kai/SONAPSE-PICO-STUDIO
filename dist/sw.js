const name="pico-cfe176c2ba27d60ce7a9d7398e0df2f0e6977d05dda2c3c8a9fc97ab8eafc069",home=new URL('./index.html',location.href).href
self.oninstall=e=>e.waitUntil(caches.open(name).then(c=>c.add(home)).then(()=>self.skipWaiting()))
self.onactivate=e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith("pico-")&&k!==name).map(k=>caches.delete(k)))).then(()=>clients.claim()))
self.onfetch=e=>{if(e.request.mode==='navigate'&&[home,new URL('./',location.href).href].includes(e.request.url))e.respondWith(caches.open(name).then(c=>c.match(home)).then(r=>r||fetch(e.request)))}