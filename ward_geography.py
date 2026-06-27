# -*- coding: utf-8 -*-
# Ward-level geography classification for Dar es Salaam, used to constrain
# which business activities can realistically be assigned to which ward.
#
# Sourced from: Wikipedia ward pages (Kawe, Msasani, Kunduchi, Mbweni),
# Kinondoni District Wikipedia page (coastline, fishing landing sites,
# BMUs), and the Dar es Salaam Marine Ecology Conservation report
# (artificialreefs.org) which lists actual marine fishing villages and
# the few inland freshwater fishing spots (small lakes/ponds).
#
# COASTAL_WARDS: wards with direct Indian Ocean access (beach, harbour,
# or peninsula). Marine fishing/aquaculture and beach-dependent activities
# are only assigned to wards in this set.
#
# INLAND_WATER_WARDS: a handful of wards with documented small lakes/ponds
# used for freshwater (not marine) fishing at a very small scale — kept
# separate and rare, not a free pass for general "fishing" activities.

COASTAL_WARDS = {
    # Kinondoni District — Indian Ocean coastline (~143km), confirmed
    # landing sites/BMUs: Msasani, Kawe, Mbweni, Kunduchi, Ununio area
    'Msasani', 'Kawe', 'Mbweni', 'Kunduchi', 'Mikocheni',  # Mikocheni borders Msasani/Kawe coastline
    'Bunju', 'Wazo',  # northern coastal wards, limestone coast around Wazo/Kunduchi

    # Ilala District — Kivukoni is the harbour-front ward (Sea View, ferry dock)
    'Kivukoni',

    # Temeke District — Kurasini (Port of Dar es Salaam), Mtoni (coastal,
    # near harbour mouth)
    'Kurasini', 'Mtoni',

    # Kigamboni District — entire district is the peninsula across the
    # harbour; Kimbiji, Mjimwema, Vijibweni, Pembamnazi are documented
    # fishing villages; Kigamboni ward itself is the beachfront/ferry side
    'Kigamboni', 'Kimbiji', 'Mjimwema', 'Vijibweni', 'Pembamnazi',
    'Tungi', 'Somangila',
}

# A few wards with documented small inland lakes/ponds used for modest
# freshwater fishing (per the Marine Ecology Conservation report) — kept
# as a separate, smaller-probability category rather than full coastal
INLAND_WATER_WARDS = {
    'Kimara',   # Ubungo — near Tegeta/Boko freshwater fishing area
    'Tandale',  # Kinondoni — near Tandale lake mentioned in the source
    'Makurumla',  # Kinondoni — near documented small lake
}

# Everything else in the dataset's 97 wards is treated as INLAND — no
# ocean/lake access, so marine fishing/aquaculture/beach-dependent
# activities should never be assigned there. This includes ALL of
# Ubungo district (Kimara excepted above for freshwater only), most of
# Ilala, most of Temeke, and the western/inland wards of Kinondoni.
