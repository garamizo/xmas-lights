"""Write out/index.html: one section per song with its grid and show videos."""
import os
import beatlab as B

HEAD = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Music-reactive tree spike</title>
<style>body{background:#111;color:#ddd;font:15px system-ui;margin:20px}video{max-width:100%;background:#000}
section{margin-bottom:36px}h2{margin:6px 0}.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
small{color:#999}</style></head><body>
<h1>Music-reactive tree: beat tracker spike</h1>
<p style="font-size:17px">▶ <a href="player.html" style="color:#ffd76a">Live player</a>: pick song, tracker and style; plays the music and draws the tree in real time.</p>
<p><b>Wave</b> (down / on / off beat, the main view): downbeat = a band in the bar's colour (red, green, gold, ice
blue) rising from the base; on-beat = soft flash on the left half; off-beat = softer warm-white flash on the right half,
scaled by the song's off-beat groove. Fixed front view (left/right need one).<br>
<b>Tick-tock</b> (the earlier, busier version, linked below each song): downbeat = whole tree + white flash and a new colour for the bar;
on-beat = half the tree by angle, alternating sides; off-beat = sparkle on the top two thirds in the opposite colour,
as bright as the song's off-beat groove (hi-hat/snare activity on past off-beats).<br>
<b>Grid</b>: six trackers side by side. Strip under each tree: top row = reference (grey; red = downbeat; short =
off-beat; future ones show what is coming), bottom row = what the tracker fired (white; red = its downbeat guess;
pink = off-beat, taller = stronger groove), orange line = now. Scores: beat / down / off F.<br>
<b>Show</b>: one tree, madmom online tracker (best live one, needs a PC).<br>
<b>Speech tests</b>: <i>*_talk</i> = audiobook speech looped over the song at the same loudness (someone talking
next to the mic; scored against the clean song's beats); <i>talk</i> = speech only, no music (the tree should stay dark).</p>
<p><small>Music (CC licensed, via librosa's example data): Admiral Bob "Choice"; Kevin MacLeod "Vibe Ace";
Karissa Hobbs "Let's Go Fishin'"; Kevin MacLeod / Tchaikovsky "Dance of the Sugar Plum Fairy"; Setuniman "Sweet Waltz". Speech: LibriVox readings (public domain) via librosa's libri1-3.</small></p>
"""
NOTES = {"choice": "drum & bass", "vibeace": "electronic", "fishin": "sung vocals (lead singer)",
         "nutcracker": "orchestral, no drums (Christmas)", "sweetwaltz": "waltz, 3 beats per bar",
         "vibeace_talk": "speech over the song, same loudness", "nutcracker_talk": "speech over the song, same loudness",
         "talk": "speech only: the tree should stay dark"}
def links(s):
    out = []
    for style, suf in (("fireworks", ""), ("tick-tock", "_ticktock")):
        for k in ("grid", "show"):
            f = f"{s}_{k}{suf}.mp4"
            if os.path.exists(os.path.join(B.HERE, "out", f)):
                out.append(f'<a href="{f}" style="color:#9cf">{style} {k}</a>')
    return " · ".join(out)


sec = "".join(f'<section><h2>{s} <small>{NOTES.get(s, "")}</small></h2><div class="row">'
              f'<video controls preload="metadata" src="{s}_grid_wave.mp4" width="900"></video>'
              f'<video controls preload="metadata" src="{s}_show_wave.mp4" width="420"></video></div>'
              f'<small>other styles: {links(s)}</small></section>\n'
              for s in B.SONGS)
with open(os.path.join(B.HERE, "out", "index.html"), "w") as f:
    f.write(HEAD + sec + "</body></html>\n")
