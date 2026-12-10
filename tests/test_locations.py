from pathlib import Path
from src.locations import import_locations_csv, locations_count, search_locations


def test_import_and_search_locations(tmp_path: Path):
    csv_file = tmp_path / "locs.csv"
    csv_file.write_text(
        "name,location_type,district,area,address,routing_number,service_hours,is_sample\n"
        "Local Office,branch,Dhaka,Motijheel,Motijheel C/A,200274036,10-4,1\n"
        "Agrabad ATM,atm,Chattogram,Agrabad,Agrabad C/A,,24h,1\n",
        encoding="utf-8",
    )
    db_file = tmp_path / "test_locations.db"
    count = import_locations_csv(csv_file, db_path=db_file)
    assert count == 2
    assert locations_count(db_path=db_file) == 2

    dhaka_branches = search_locations("Find branch in Dhaka", db_path=db_file)
    assert len(dhaka_branches) == 1
    assert dhaka_branches[0]["name"] == "Local Office"

    no_match = search_locations("Sylhet", db_path=db_file)
    assert no_match == []
