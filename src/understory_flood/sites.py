"""Study basin definitions for cross-region sub-canopy flood mapping."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BasinSite:
    name: str
    display_name: str
    state: str
    ecoregion: str
    epsg: int
    bbox_wgs84: tuple[float, float, float, float]  # (lon_min, lat_min, lon_max, lat_max)
    wet_window: str
    dry_window: str
    event_note: str


SITES: dict[str, BasinSite] = {
    "congaree_sc": BasinSite(
        name="congaree_sc",
        display_name="Congaree National Park",
        state="SC",
        ecoregion="Bottomland hardwood floodplain",
        epsg=32617,
        bbox_wgs84=(-80.88, 33.77, -80.76, 33.85),
        wet_window="2020-02-01/2020-02-28",
        dry_window="2020-07-01/2020-08-31",
        event_note="February 2020 Congaree River flood crest",
    ),
    "roanoke_nc": BasinSite(
        name="roanoke_nc",
        display_name="Roanoke River NWR",
        state="NC",
        ecoregion="Cypress-tupelo forested wetland",
        epsg=32618,
        bbox_wgs84=(-77.18, 35.84, -77.06, 35.92),
        wet_window="2018-09-16/2018-10-15",
        dry_window="2018-07-01/2018-08-31",
        event_note="Hurricane Florence post-landfall flooding (Sep 2018)",
    ),
    "atchafalaya_la": BasinSite(
        name="atchafalaya_la",
        display_name="Atchafalaya Basin",
        state="LA",
        ecoregion="Subtropical swamp forest",
        epsg=32615,
        bbox_wgs84=(-91.68, 29.89, -91.56, 29.97),
        wet_window="2019-06-01/2019-07-15",
        dry_window="2019-10-01/2019-11-30",
        event_note="2019 Mississippi-Atchafalaya high-water event",
    ),
}
