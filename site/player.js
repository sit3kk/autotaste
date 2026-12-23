// Turns links to MP3 files into players. Without JavaScript the links still work.
const all = [];

function button(text, onclick) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  b.onclick = onclick;
  return b;
}

function player(links) {
  const box = document.createElement("div");
  box.className = "player";
  const audio = links.map((a) => Object.assign(new Audio(a.href), { preload: "none" }));
  audio.forEach((a) => (a.controls = true));
  let now = 0;

  const show = (i) => {
    audio.forEach((a, k) => (a.hidden = k !== i));
    tabs.forEach((t, k) => t.setAttribute("aria-pressed", k === i));
  };
  // Both versions have the same length, so switching keeps the position.
  const choose = async (i) => {
    if (i === now) return;
    const from = audio[now], to = audio[i], playing = !from.paused;
    from.pause();
    now = i;
    show(i);
    to.volume = from.volume;
    if (to.readyState < 1) {
      to.load();
      await new Promise((ok) => to.addEventListener("loadedmetadata", ok, { once: true }));
    }
    to.currentTime = from.currentTime;
    if (playing && now === i) to.play();
  };

  const tabs = links.length > 1 ? links.map((a, i) => button(a.textContent, () => choose(i))) : [];
  if (tabs.length) {
    const row = document.createElement("div");
    row.append(...tabs);
    box.append(row);
  }
  box.append(...audio);
  audio.forEach((a) => {
    all.push(a);
    a.addEventListener("play", () => all.forEach((o) => o !== a && o.pause()));
  });
  show(0);
  return box;
}

document.querySelectorAll("p, td").forEach((el) => {
  const links = [...el.querySelectorAll('a[href$=".mp3"]')];
  if (links.length) el.replaceChildren(player(links));
});
