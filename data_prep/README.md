# data_prep

Our data preparation script. It fills the anchor channel with one of the anchors (fixed, fixed over the training days only, last week, rolling three-week mean, expanding mean, expanding time-of-day mean), optionally for the next hour, and drops the first-week windows. The anchor tests are here too.
