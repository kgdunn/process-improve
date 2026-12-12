- **factori.al: an error in the bar no longer covers what is kept under the bar.** An error has rows of its
  own in the bar, which is taller while it shows. The map beside the run sheet was held 62 px from the top of
  the window, and a section scrolled to 120 px, whatever the bar's height: both went under a tall error. The
  page now measures the bar, and the map beside the run sheet, a floating map and a section scrolled to follow
  it. While Python starts on a phone, the status line has room for two rows, so a line of two rows no longer
  moves the page under it by a row (#1849).
