# SCALE project website

A responsive, publication-style research website for **SCALE: Towards Whole-Slide
Counterfactual Explanations in Cancer Histopathology**. It uses plain HTML, CSS,
and JavaScript. No Node installation, build step, backend, or API key is needed.

The site includes real saved histology examples, an accessible original/edited
comparison, selected-cell overlays, eight saved generation states, their regional
classifier trajectory, and a whole-slide concept visualization. Images are
optimized WebP exports, with checksums and source paths in
[`assets/provenance.json`](assets/provenance.json). The numerical data are in
[`assets/showcase-data.json`](assets/showcase-data.json).

## Preview locally

From the research repository root:

```bash
python -m http.server 8000 --directory website
```

Open <http://localhost:8000>. If running on a remote machine, forward its port
8000 to your computer with your normal SSH or editor port-forwarding workflow.
You can also open `website/index.html` directly: no data fetch is required.

## Host on the existing GitHub repository

Expected project URL: **https://w8yi.github.io/wsi-cf/**.
This URL becomes live only after GitHub Pages is enabled and deployment succeeds.

1. Ensure `website/` and `.github/workflows/deploy-scale.yml` are on `main` in
   <https://github.com/W8Yi/wsi-cf>. Only add the website files when committing;
   this research working tree may contain unrelated experiments.
2. Open <https://github.com/W8Yi/wsi-cf/settings/pages>.
3. Under **Build and deployment → Source**, choose **GitHub Actions**.
4. Open <https://github.com/W8Yi/wsi-cf/actions>, select **Deploy SCALE website**,
   and choose **Run workflow → main → Run workflow**. A later push changing the
   website will deploy automatically.
5. When the deployment completes, open the URL in the workflow’s `github-pages`
   environment, normally <https://w8yi.github.io/wsi-cf/>.

If the files have not been pushed yet, use an isolated website branch, review the
commit, and merge it into `main`. For example, after checking the working tree:

```bash
git switch -c feat/scale-website
git add website .github/workflows/deploy-scale.yml
git commit -m "Add SCALE research website and GitHub Pages deployment"
git push -u origin feat/scale-website
```

Open and merge a pull request on GitHub, then complete steps 2–5. Do not add
unrelated research changes to the commit. Do not reset or overwrite your local
research branch to publish the website.

The workflow uploads only `website/`, including small maintenance files. It does
not upload the rest of the research repository, model weights, raw slides, or
experiment folders. Git LFS downloads are disabled for this deployment. The
website has no environment secrets to configure.

GitHub’s official instructions:
[configuring a publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
and [creating a Pages site](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site).

## Use a separate website repository instead

To publish as `https://YOUR-USERNAME.github.io/scale/`:

1. Create a public GitHub repository named `scale`.
2. Copy the **contents** of `website/` to its root, excluding this repository’s
   `.git` directory. The research source and model files are not needed.
3. Commit and push those files to its `main` branch.
4. In **Settings → Pages**, select **Deploy from a branch → main → / (root)**,
   then **Save**. The included `.nojekyll` makes this a plain static site.
5. Update the canonical URL and Open Graph URLs in `index.html` to your new URL.

All asset paths are relative, so the site supports a project subpath or a custom
domain. Follow [GitHub’s custom-domain guide](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site)
if you later add your own domain.

## Add authors and the paper

Edit [`site.config.js`](site.config.js):

```javascript
window.SCALE_CONFIG = {
  repositoryUrl: "https://github.com/W8Yi/wsi-cf",
  authors: [
    { name: "Full Name", affiliation: "University", url: "https://your-profile.example" },
  ],
  paperUrl: "https://your-real-paper-url.example",
  citation: "YOUR FINAL BIBTEX ENTRY",
};
```

Empty author and paper fields stay hidden. Author order follows the array.
Affiliations are deduplicated. No author list, venue, DOI, or paper link is
invented. The default BibTeX explicitly references the code repository.

Text and section structure live in `index.html`, styles in `styles.css`, and
interactions in `site.js`. Update the metadata/social image URLs in `index.html`
if you change the hosting address.

## Review the larger counterfactual collection

The gallery adds **40 saved examples: 35 regional images and five whole-slide
previews**. It spans breast, colorectal, head-and-neck, kidney, lung, and prostate
settings, including lung subtype steering and three prostate morphology
directions. Cancer type and image scope can be filtered independently.

Open `/review.html` on your site, or `http://localhost:8000/review.html` during
local preview. Inspect a pair with the comparison slider, mark **Keep / Maybe /
Skip**, and optionally add a note. **Export review choices** downloads a JSON
file with stable example IDs and your decisions. Choices stay in your browser’s
local storage; they are not uploaded. Export before clearing browser storage.

Ten examples have matching recorded whole-slide scores: five whole-slide
previews and five edited lung regions whose features were reinserted for slide
scoring. The other 30 are explicitly qualitative. A region image and a
whole-slide classifier score are labeled separately.

The curated source list is `gallery_selection.json`. `assets/gallery-data.json`
contains exact source/manifest paths, source and exported-image checksums,
recorded scores, and policy provenance. No tissue is retouched for the website.
Selection is preliminary visual curation, not an independent pathology review;
some saved examples have visible edit boundaries.

To rebuild the gallery from retained experiment files:

```bash
/common/users/wq50/envs/pace/bin/python website/prepare_gallery.py
```

The local audit folder `artifacts/scale_gallery_review_20261128/` contains the
broader candidate inventory, task-level candidate contact sheets, four contact
sheets of the 40 selected examples, and `selected_examples.csv` with exact paths.
Hosting the exported gallery needs no Python, model files, or raw slides.

## Scientific scope

- The HPV images and probabilities are the historical **regional** showcase,
  using its saved policy. They are not whole-slide performance estimates.
- The COAD example is qualitative; this site does not attach invented classifier
  scores to it.
- The concept map is a separate slide visualization, not the slide that contains
  the regional examples.
- Current default progressive policies may produce a different window sequence.
- No aggregate benchmark rates, clinical validation, causal claims, publication
  status, or Nature affiliation are implied.

To rebuild the exported images and data from the existing local artifacts:

```bash
/common/users/wq50/envs/pace/bin/python website/prepare_assets.py
```

This optional maintenance command uses Pillow and saved artifacts. Hosting and
viewing the exported website do not require the original artifacts or ML models.
