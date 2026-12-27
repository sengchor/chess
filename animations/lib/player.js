// The bar below the picture: play / pause, one segment per scene to click or drag, and the time.
//
// Keys: Space = pause / continue, Left / Right = step one second, R = restart,
//       1-9 and 0 (for 10) = go to a scene, H = hide or show the bar (for recording)
import { gsap } from "gsap";

const SNAP_PIXELS = 7;  // dragging this close to the start of a scene lands exactly on it
const PLAY_ICON = "M4 2l12 7-12 7z", PAUSE_ICON = "M3 2h4v14H3zM11 2h4v14h-4z";

const formatTime = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

/** chapters: [{ name, start, end }] in seconds, one after another. */
export function createPlayer(movie, chapters) {
  const duration = movie.duration();
  const bar = document.getElementById("player");
  bar.innerHTML = `
    <button type="button" tabindex="-1"><svg viewBox="0 0 18 18"><path></path></svg></button>
    <div class="track"><div class="handle"></div></div>
    <div class="time"></div>`;
  const button = bar.querySelector("button"), icon = bar.querySelector("path");
  const track = bar.querySelector(".track"), handle = bar.querySelector(".handle");
  const time = bar.querySelector(".time");

  const segments = chapters.map(({ name, start, end }, i) => {
    const segment = document.createElement("div");
    segment.className = "chapter";
    segment.style.flexGrow = end - start;
    segment.innerHTML = '<div class="line"><div class="fill"></div></div><div class="name"></div>';
    segment.querySelector(".name").textContent = `${i + 1}  ${name}`;
    segment.title = name;
    track.insertBefore(segment, handle);
    return { segment, fill: segment.querySelector(".fill"), start, end };
  });

  const togglePlay = () => (movie.progress() === 1 ? movie.restart() : movie.paused(!movie.paused()));

  function update() {
    const now = movie.time();
    const isPlaying = !movie.paused() && now < duration;
    icon.setAttribute("d", isPlaying ? PAUSE_ICON : PLAY_ICON);
    button.title = isPlaying ? "Pause (Space)" : "Play (Space)";
    handle.style.left = `${(now / duration) * 100}%`;
    time.textContent = `${formatTime(now)} / ${formatTime(duration)}`;
    segments.forEach(({ segment, fill, start, end }, i) => {
      const isLast = i === segments.length - 1;
      fill.style.transform = `scaleX(${gsap.utils.clamp(0, 1, (now - start) / (end - start))})`;
      segment.classList.toggle("current", now >= start && (now < end || isLast));
    });
  }
  gsap.ticker.add(update);
  update();

  // Click or drag on the track. The movie waits while dragging, then goes on if it was playing.
  let resumeAfterDrag = false;
  function seekToPointer(event) {
    const { left, width } = track.getBoundingClientRect();
    const x = gsap.utils.clamp(0, width, event.clientX - left);
    const near = chapters.find(({ start }) => Math.abs((start / duration) * width - x) <= SNAP_PIXELS);
    movie.pause(near ? near.start : (x / width) * duration);
  }
  track.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    resumeAfterDrag = !movie.paused();
    track.setPointerCapture(event.pointerId);
    seekToPointer(event);
  });
  track.addEventListener("pointermove", (event) => {
    if (track.hasPointerCapture(event.pointerId)) seekToPointer(event);
  });
  track.addEventListener("lostpointercapture", () => {
    if (resumeAfterDrag) movie.play();
  });

  button.addEventListener("mousedown", (event) => event.preventDefault());  // leave Space to the page
  button.addEventListener("click", togglePlay);

  addEventListener("keydown", (event) => {
    const digit = /^Digit([0-9])$/.exec(event.code)?.[1];
    const chapter = chapters[digit === "0" ? 9 : digit - 1];
    if (event.code === "Space") {
      if (!event.repeat) togglePlay();  // a held key would flip pause on and off
    } else if (event.code === "KeyR") movie.restart();
    else if (event.code === "KeyH") bar.hidden = !bar.hidden;
    else if (event.code === "ArrowRight") movie.pause(Math.min(movie.time() + 1, duration));
    else if (event.code === "ArrowLeft") movie.pause(Math.max(movie.time() - 1, 0));
    else if (chapter) movie.play(chapter.start);
    else return;
    event.preventDefault();
  });
  window.focus();  // take the keyboard without a click, where the browser allows it
}
