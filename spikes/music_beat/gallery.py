"""Write out/index.html: one section per song with its grid and show videos."""
import os
import beatlab as B

HEAD = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Music-reactive tree spike</title>
<style>body{background:#111;color:#ddd;font:15px system-ui;margin:20px}video{max-width:100%;background:#000}
section{margin-bottom:36px}h2{margin:6px 0}.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
small{color:#999}</style></head><body>
<h1>Music-reactive tree: beat tracker spike</h1>
<p><b>Grid</b>: six trackers side by side, fireworks style (burst per beat, big burst + white flash per downbeat).
Strip under each tree: top row = reference beats (grey; red = downbeat; future ones show what is coming),
bottom row = what the tracker fired (white; red = its downbeat guess), orange line = now.<br>
<b>Show</b>: one tree, madmom online tracker (best live one, needs a PC), fireworks.<br>
<b>Speech tests</b>: <i>*_talk</i> = audiobook speech looped over the song at the same loudness (someone talking
next to the mic; scored against the clean song's beats); <i>talk</i> = speech only, no music (the tree should stay dark).</p>
<p><small>Music (CC licensed, via librosa's example data): Admiral Bob "Choice"; Kevin MacLeod "Vibe Ace";
Karissa Hobbs "Let's Go Fishin'"; Kevin MacLeod / Tchaikovsky "Dance of the Sugar Plum Fairy"; Setuniman "Sweet Waltz". Speech: LibriVox readings (public domain) via librosa's libri1-3.</small></p>
"""
sec = "".join(f'<section><h2>{s}</h2><div class="row">'
              f'<video controls preload="metadata" src="{s}_grid.mp4" width="900"></video>'
              f'<video controls preload="metadata" src="{s}_show.mp4" width="420"></video></div></section>\n'
              for s in B.SONGS)
with open(os.path.join(B.HERE, "out", "index.html"), "w") as f:
    f.write(HEAD + sec + "</body></html>\n")
