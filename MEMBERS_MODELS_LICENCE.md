# Licence of the members' models

This licence covers the model weights of the **Railway** and **Power lines**
classifiers of the LiDAR AI Classifier plugin (the "members' models"). The
plugin's source code is under GPL-3.0-or-later and is not covered by this
licence; the weights of the free classifiers keep their own licences (see the
README, section *Model weights*).

The Railway and the Power lines weights are © 2026 Abderrazzaq
Kharroubi, who holds all rights in them.

## What a licence key allows

A licence key bought for one of these models allows its holder to:

- use the weights of the model the key covers, through the LiDAR AI
  Classifier plugin, for any purpose, **commercial work included**;
- on the number of installations the key allows (two), and on another
  installation after removing the key from one of them. One installation is
  one licence folder of the plugin: normally one user account on one
  computer, whatever the number of QGIS versions and profiles of that
  account. A sandboxed QGIS (for example the Flathub package) keeps its own
  folder, so next to a native QGIS on the same account it counts as a second
  installation;
- for the period of the key: one year from the purchase (not from the first
  activation), followed by 14 days of grace. During the days of grace the
  installations already activated keep working and can still download the
  model; a new installation cannot be activated after the end date.

The licence covers the use of the model through the plugin. It gives no right
to use the weights file in other software.

The holder keeps every right they have in the point clouds they classify and
in the results produced with the model, also after the key has ended; this
licence claims nothing on them.

## What it does not allow

- Giving, publishing, selling, renting or lending the weights file, or any
  copy or modified version of it, to anyone else.
- Using the weights after the key has ended, or on more installations than
  the key allows.
- Removing or getting around the licence check of the plugin.

Copies made by the holder's own backups or by the synchronisation of their
user profile (backup disks, backup services, roaming profiles) are allowed,
as long as the weights are used only on the installations the key allows.

## End of a key

A key ends at the end of its period and its days of grace, or earlier when
its purchase is refunded in full or the store withdraws the licence. The
right to use the model ends at that moment. The plugin applies it at its
next check with the licence service: an installation that stays offline
keeps working until then, at the latest until its own time limit. Results
already produced stay the holder's.

## What the models are for

- **Railway**: dense point clouds of railway corridors. It has not been
  validated on sparse airborne data or in tunnels.
- **Power lines**: airborne or drone point clouds of power line corridors.
  It is not meant for city centres, and it can label the upper parts of
  towers higher than about 60 m as wire.
- Both need an NVIDIA GPU. Their results are predictions: check them before
  relying on them.

## Purchase

Keys are sold through Polar (polar.sh), which acts as the merchant of record:
payment, invoices, taxes and refunds follow Polar's terms.

A purchase is refunded in full on request within 14 days of the purchase,
for any reason: write to the address under *Contact* from the e-mail
address used for the purchase. The key ends when the refund is made.

## No warranty

The model's results are predictions that should be checked before use. The
weights are provided as they are, without warranty of any kind, to the extent
allowed by the applicable law.

## Railway weights published in plugin version 1.3

The Railway weights file once published openly with version 1.3 of the
plugin was released under the CC BY-NC-SA 4.0 licence, and that grant stays
valid for that file. A licence key adds what CC BY-NC-SA 4.0 does not give:
commercial use.

## Contact

Abderrazzaq Kharroubi, akharroubi2@gmail.com
