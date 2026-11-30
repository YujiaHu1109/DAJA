(() => {
  const operationNames = { add: 'Addition', remove: 'Removal', replace: 'Replacement' };
  const comparisonOrder = ['Source', 'AvED', 'AVI-Edit', 'InstructAV2AV', 'UniAVC', 'MiniMax-H3', 'DAJA'];

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function player(item, method, caption = method) {
    const media = item.media[method];
    const figure = element('figure', 'player');
    const label = element('figcaption', caption === 'DAJA' ? 'ours' : '', caption);
    const video = element('video');
    video.controls = true;
    video.playsInline = true;
    video.preload = 'none';
    video.poster = media.poster;
    video.src = media.video;
    video.setAttribute('aria-label', caption + ' — ' + item.instruction);
    if (caption !== method) video.setAttribute('aria-describedby', 'more-add-config');
    figure.append(label, video);
    return figure;
  }

  function pair(item, featured = false) {
    const article = element('article', 'case-pair');
    article.dataset.case = item.id;
    article.dataset.op = item.op;
    if (featured) article.append(element('h3', 'operation', operationNames[item.op]));
    const clips = element('div', 'pair-clips');
    clips.append(player(item, 'Source'), player(item, item.result, 'DAJA'));
    article.append(element('p', 'instruction', item.instruction), clips);
    return article;
  }

  for (const item of CASES) {
    if (item.section === 'teaser') {
      document.querySelector('#teaser-cases').append(pair(item, true));
    } else if (item.section === 'comparison') {
      const row = element('article', 'comparison-row');
      row.dataset.case = item.id;
      row.dataset.op = item.op;
      row.append(element('h3', 'instruction', item.instruction));
      const track = element('div', 'comparison-track');
      track.setAttribute('aria-label', 'Source and six methods — ' + item.instruction);
      track.setAttribute('role', 'region');
      track.tabIndex = 0;
      for (const method of comparisonOrder) track.append(player(item, method));
      row.append(track);
      document.querySelector('#comparison-rows').append(row);
    }
  }

  for (const [op, name] of Object.entries(operationNames)) {
    const row = element('section', 'more-row');
    row.dataset.op = op;
    const title = element('h3', 'operation', name);
    title.id = 'more-' + op;
    row.setAttribute('aria-labelledby', title.id);
    const examples = element('div', 'more-pairs');
    examples.setAttribute('role', 'group');
    examples.setAttribute('aria-labelledby', title.id);
    examples.tabIndex = 0;
    const items = CASES.filter(item => item.section === 'gallery' && item.op === op);
    for (const item of items) {
      examples.append(pair(item));
    }
    row.append(title, examples);
    if (items.every(item => item.result === 'Two-stage + H3 Base') && items.length) {
      const note = element('p', 'configuration-note', 'These two examples use DAJA’s two-stage planner with the H3 Base generator.');
      note.id = 'more-add-config';
      row.append(note);
    }
    document.querySelector('#more-rows').append(row);
  }

  document.addEventListener('play', event => {
    if (!(event.target instanceof HTMLVideoElement)) return;
    for (const video of document.querySelectorAll('video')) {
      if (video !== event.target && !video.paused) video.pause();
    }
  }, true);

  document.querySelector('#copy').addEventListener('click', async event => {
    const button = event.currentTarget;
    const citation = document.querySelector('#bib');
    try {
      await navigator.clipboard.writeText(citation.textContent);
      button.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Citation selected';
    }
    setTimeout(() => { button.textContent = 'Copy citation'; }, 1600);
  });
})();
