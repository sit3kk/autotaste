// Turns links to MP3 files into players. Without JavaScript the links still work.
const players = [];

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
  let now = 0, position = 0, playing = false, waiting = false, turn = 0;

  const show = (i) => {
    audio.forEach((a, k) => (a.hidden = k !== i));
    tabs.forEach((t, k) => t.setAttribute("aria-pressed", k === i));
  };
  const stop = () => {
    playing = false;
    audio.forEach((a) => a.pause());
  };
  // Both versions have the same length, so switching keeps the position.
  const choose = async (i) => {
    if (i === now) return;
    const from = audio[now], to = audio[i], mine = ++turn;
    // A version that is still loading does not know the position yet.
    if (!waiting) {
      position = from.currentTime;
      playing = !from.paused;
    }
    from.pause();
    now = i;
    show(i);
    to.volume = from.volume;
    to.muted = from.muted;
    // Loading resets the speed to the default one.
    to.defaultPlaybackRate = to.playbackRate = from.playbackRate;
    waiting = to.readyState < 1;
    if (waiting) {
      const loaded = new Promise((ok) => to.addEventListener("loadedmetadata", ok, { once: true }));
      if (to.networkState !== HTMLMediaElement.NETWORK_LOADING) to.load();
      await loaded;
      if (mine !== turn) return;
      waiting = false;
    }
    to.currentTime = position;
    if (playing) to.play();
  };

  const tabs = links.length > 1 ? links.map((a, i) => button(a.textContent, () => choose(i))) : [];
  if (tabs.length) {
    const row = document.createElement("div");
    row.append(...tabs);
    box.append(row);
  }
  box.append(...audio);
  audio.forEach((a) => {
    a.addEventListener("play", () => {
      if (a.paused) return;
      playing = true;
      players.forEach((p) => p !== stop && p());
    });
    a.addEventListener("pause", () => a === audio[now] && !waiting && (playing = false));
  });
  players.push(stop);
  show(0);
  return box;
}

document.querySelectorAll("p, td").forEach((el) => {
  const links = [...el.querySelectorAll('a[href$=".mp3"]')];
  if (links.length) el.replaceChildren(player(links));
});
