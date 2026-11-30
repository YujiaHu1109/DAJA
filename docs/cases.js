const CASES = [
  {
    "id": "rooster",
    "op": "add",
    "section": "comparison",
    "instruction": "Add a rooster.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/rooster/source.mp4",
        "poster": "media/rooster/source.webp"
      },
      "DAJA": {
        "video": "media/rooster/daja.mp4",
        "poster": "media/rooster/daja.webp"
      },
      "MiniMax-H3": {
        "video": "media/rooster/h3.mp4",
        "poster": "media/rooster/h3.webp"
      },
      "AvED": {
        "video": "media/rooster/aved.mp4",
        "poster": "media/rooster/aved.webp"
      },
      "AVI-Edit": {
        "video": "media/rooster/avi-edit.mp4",
        "poster": "media/rooster/avi-edit.webp"
      },
      "InstructAV2AV": {
        "video": "media/rooster/instructav2av.mp4",
        "poster": "media/rooster/instructav2av.webp"
      },
      "UniAVC": {
        "video": "media/rooster/uniavc.mp4",
        "poster": "media/rooster/uniavc.webp"
      }
    }
  },
  {
    "id": "seagull",
    "op": "remove",
    "section": "comparison",
    "instruction": "Remove the seagull.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/seagull/source.mp4",
        "poster": "media/seagull/source.webp"
      },
      "DAJA": {
        "video": "media/seagull/daja.mp4",
        "poster": "media/seagull/daja.webp"
      },
      "MiniMax-H3": {
        "video": "media/seagull/h3.mp4",
        "poster": "media/seagull/h3.webp"
      },
      "AvED": {
        "video": "media/seagull/aved.mp4",
        "poster": "media/seagull/aved.webp"
      },
      "AVI-Edit": {
        "video": "media/seagull/avi-edit.mp4",
        "poster": "media/seagull/avi-edit.webp"
      },
      "InstructAV2AV": {
        "video": "media/seagull/instructav2av.mp4",
        "poster": "media/seagull/instructav2av.webp"
      },
      "UniAVC": {
        "video": "media/seagull/uniavc.mp4",
        "poster": "media/seagull/uniavc.webp"
      }
    }
  },
  {
    "id": "shaver-fan",
    "op": "replace",
    "section": "comparison",
    "instruction": "Replace the electric shaver with a fan.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/shaver-fan/source.mp4",
        "poster": "media/shaver-fan/source.webp"
      },
      "DAJA": {
        "video": "media/shaver-fan/daja.mp4",
        "poster": "media/shaver-fan/daja.webp"
      },
      "MiniMax-H3": {
        "video": "media/shaver-fan/h3.mp4",
        "poster": "media/shaver-fan/h3.webp"
      },
      "AvED": {
        "video": "media/shaver-fan/aved.mp4",
        "poster": "media/shaver-fan/aved.webp"
      },
      "AVI-Edit": {
        "video": "media/shaver-fan/avi-edit.mp4",
        "poster": "media/shaver-fan/avi-edit.webp"
      },
      "InstructAV2AV": {
        "video": "media/shaver-fan/instructav2av.mp4",
        "poster": "media/shaver-fan/instructav2av.webp"
      },
      "UniAVC": {
        "video": "media/shaver-fan/uniavc.mp4",
        "poster": "media/shaver-fan/uniavc.webp"
      }
    }
  },
  {
    "id": "alarm-person",
    "op": "add",
    "section": "teaser",
    "instruction": "Add a person fiddling with a ringing alarm clock.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/alarm-person/source.mp4",
        "poster": "media/alarm-person/source.webp"
      },
      "DAJA": {
        "video": "media/alarm-person/daja.mp4",
        "poster": "media/alarm-person/daja.webp"
      }
    }
  },
  {
    "id": "horse-road",
    "op": "add",
    "section": "gallery",
    "instruction": "Add a horse and the sound of its footsteps on the road.",
    "result": "Two-stage + H3 Base",
    "media": {
      "Source": {
        "video": "media/horse-road/source.mp4",
        "poster": "media/horse-road/source.webp"
      },
      "Two-stage + H3 Base": {
        "video": "media/horse-road/h3-base-twostage.mp4",
        "poster": "media/horse-road/h3-base-twostage.webp"
      }
    }
  },
  {
    "id": "duck-raft",
    "op": "add",
    "section": "gallery",
    "instruction": "Add a quacking duck to the bamboo raft.",
    "result": "Two-stage + H3 Base",
    "media": {
      "Source": {
        "video": "media/duck-raft/source.mp4",
        "poster": "media/duck-raft/source.webp"
      },
      "Two-stage + H3 Base": {
        "video": "media/duck-raft/h3-base-twostage.mp4",
        "poster": "media/duck-raft/h3-base-twostage.webp"
      }
    }
  },
  {
    "id": "car",
    "op": "remove",
    "section": "teaser",
    "instruction": "Remove the car.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/car/source.mp4",
        "poster": "media/car/source.webp"
      },
      "DAJA": {
        "video": "media/car/daja.mp4",
        "poster": "media/car/daja.webp"
      }
    }
  },
  {
    "id": "bar-dialogue",
    "op": "remove",
    "section": "gallery",
    "instruction": "Remove the person holding a glass in the bar scene and the spoken dialogue about Robin Hood and Maid Marian.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/bar-dialogue/source.mp4",
        "poster": "media/bar-dialogue/source.webp"
      },
      "DAJA": {
        "video": "media/bar-dialogue/daja.mp4",
        "poster": "media/bar-dialogue/daja.webp"
      }
    }
  },
  {
    "id": "alarm-clock",
    "op": "remove",
    "section": "gallery",
    "instruction": "Remove the alarm clock from the entire clip.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/alarm-clock/source.mp4",
        "poster": "media/alarm-clock/source.webp"
      },
      "DAJA": {
        "video": "media/alarm-clock/daja.mp4",
        "poster": "media/alarm-clock/daja.webp"
      }
    }
  },
  {
    "id": "sheep-cow",
    "op": "replace",
    "section": "teaser",
    "instruction": "Replace the sheep with a cow.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/sheep-cow/source.mp4",
        "poster": "media/sheep-cow/source.webp"
      },
      "DAJA": {
        "video": "media/sheep-cow/daja.mp4",
        "poster": "media/sheep-cow/daja.webp"
      }
    }
  },
  {
    "id": "cows-sheep",
    "op": "replace",
    "section": "gallery",
    "instruction": "Replace the cows with sheep and replace the cows' lowing with sheep bleating, while preserving the field and unrelated sounds.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/cows-sheep/source.mp4",
        "poster": "media/cows-sheep/source.webp"
      },
      "DAJA": {
        "video": "media/cows-sheep/daja.mp4",
        "poster": "media/cows-sheep/daja.webp"
      }
    }
  },
  {
    "id": "chicken-duck",
    "op": "replace",
    "section": "gallery",
    "instruction": "Replace the chicken with a duck and replace the chicken clucking with duck quacking, while preserving the enclosure and unrelated sounds.",
    "result": "DAJA",
    "media": {
      "Source": {
        "video": "media/chicken-duck/source.mp4",
        "poster": "media/chicken-duck/source.webp"
      },
      "DAJA": {
        "video": "media/chicken-duck/daja.mp4",
        "poster": "media/chicken-duck/daja.webp"
      }
    }
  }
];
