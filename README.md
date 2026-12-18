# 67 Superintelligence Labs

Brainrot for a better world.

Source for https://67-superintelligence-labs.github.io. Static HTML and one stylesheet, served off GitHub Pages.

Each project gets a page in `work/`, copied from `work/_template.html`. Styling is all in `assets/site.css`. `work/gpt2/` holds the in-browser GPT-2 demo and its weights. Leave `.nojekyll` alone: without it Pages runs Jekyll, which hides anything starting with an underscore.

Preview with `python3 -m http.server 8000`. 404s only resolve on the real site.
