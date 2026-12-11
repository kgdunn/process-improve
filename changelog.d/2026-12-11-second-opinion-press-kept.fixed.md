- Second opinion: a press on a step's "View result" opens its result, though the next call
  starts or ends during the press. Each row of the table was made anew, and the page scrolled to
  keep its status line on the screen, so the press ended on another button and the browser sent
  no click: on a phone, and in WebKit, Safari's engine (#1686). A row that has not changed is now
  kept, and the page is not scrolled while a pointer is down.
