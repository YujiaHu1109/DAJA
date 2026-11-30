RESOLUTIONS = {"hd": (1344, 768), "low": (576, 320)}


def add_resolution_argument(parser):
    parser.add_argument(
        "--resolution",
        choices=RESOLUTIONS,
        default="hd",
        type=lambda value: "low" if value == "standard" else value,
        help="Output size defaults to 1344x768. Use --resolution low for 576x320.",
    )
