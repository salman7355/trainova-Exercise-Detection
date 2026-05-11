import argparse

from src.exercises.Lunges import Lunges
from src.exercises.Pushup import Pushup
from src.exercises.Plank import Plank
from src.exercises.ShoulderTap import ShoulderTap
from src.exercises.Squat import Squat


class GymLytics:
    def __init__(self):
        self.pushup = Pushup()
        self.plank = Plank()
        self.squat = Squat()
        self.shoulderTap = ShoulderTap()
        self.lunges = Lunges()

    def rep(self, exercise_type, source):
        if exercise_type.lower() == "pushup":
            self.pushup.exercise(source)
        elif exercise_type.lower() == "squat":
            self.squat.exercise(source)
        elif exercise_type.lower() == "plank":
            self.plank.exercise(source)
        elif exercise_type.lower() == "shouldertap":
            self.shoulderTap.exercise(source)
        elif exercise_type.lower() == "lunges":
            self.lunges.exercise(source)
        else:
            raise ValueError(
                f"Input '{exercise_type}' and/or '{source}' is not correct.\n"
                "Kindly refer to the documentation."
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-type', "--type", required=True, help="Type of exercise", type=str)
    parser.add_argument('-source', "--source", required=True, help="Path to video source", type=str)
    args = parser.parse_args()

    exercise_type = args.type  # ✅ renamed from 'type' to avoid shadowing the built-in
    source = int(args.source) if args.source.isdigit() else args.source

    gym = GymLytics()
    gym.rep(exercise_type, source)