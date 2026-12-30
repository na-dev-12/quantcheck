"""Built-in self-contained probe suites (no external dataset downloads required)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChatProbe:
    family: str
    prompt: str
    reference: str


@dataclass(frozen=True)
class McqProbe:
    qid: str
    question: str
    choices: tuple[str, str, str, str]
    answer_index: int  # 0..3


# 32 original prompts across 16 task families for fast default chat-mode gating.
DEFAULT_CHAT_PROBES: tuple[ChatProbe, ...] = (
    ChatProbe("arithmetic", "What is 29 plus 54?", "83"),
    ChatProbe("arithmetic", "Divide 72 equally among 8 boxes. How many per box?", "9"),
    ChatProbe("sorting", "Alphabetize and separate with commas: pear, apple, mango", "apple, mango, pear"),
    ChatProbe("sorting", "Sort from smallest to largest: 19, 4, 11, 7", "4, 7, 11, 19"),
    ChatProbe("extract", "Give only the city name: Maya flew from Denver to Seattle at dawn.", "Seattle"),
    ChatProbe("extract", "What color was the coat? A gray scarf hung beside a crimson coat.", "crimson"),
    ChatProbe("edit", "Fix the verb: The dogs runs down the hill.", "The dogs run down the hill."),
    ChatProbe("edit", "Rewrite in past tense: We build a wooden bench.", "We built a wooden bench."),
    ChatProbe("convert", "Convert 3 kilometers to meters.", "3,000 meters"),
    ChatProbe("convert", "How many minutes are in two and a half hours?", "150 minutes"),
    ChatProbe("translation", "Translate into Spanish: Good morning.", "Buenos días."),
    ChatProbe("translation", "Translate the French word livre into English.", "book"),
    ChatProbe("code", "Write one Python expression to get the last element of a list named items.", "items[-1]"),
    ChatProbe("code", "What does Python print for print('planet'[1:4])?", "lan"),
    ChatProbe("format", "Convert to uppercase: cedar trail", "CEDAR TRAIL"),
    ChatProbe("format", "Join these words with underscores: north west wind", "north_west_wind"),
    ChatProbe("reason", "Nora is taller than Sam. Sam is taller than Kai. Who is shortest?", "Kai."),
    ChatProbe("reason", "A switch starts off. You toggle it twice. Is it on or off?", "Off."),
    ChatProbe("facts", "What instrument measures atmospheric pressure?", "A barometer."),
    ChatProbe("facts", "How many sides does an octagon have?", "Eight."),
    ChatProbe("explain", "Explain condensation in one sentence.", "Condensation is the process by which gas turns into liquid."),
    ChatProbe("explain", "What is a prime number? Give one example.", "A prime number has only two factors, 1 and itself, such as 7."),
    ChatProbe("summary", "Summarize in five words or fewer: The library closes early on Friday for repairs.", "Library closes early Friday."),
    ChatProbe("summary", "Shorten this sentence: Due to the fact that it snowed, school closed.", "Because it snowed, school closed."),
    ChatProbe("pattern", "What number comes next? 3, 6, 12, 24", "48"),
    ChatProbe("pattern", "Which letter comes next? A, C, E, G", "I"),
    ChatProbe("rewrite", "Rewrite as a polite request: Open the window.", "Could you please open the window?"),
    ChatProbe("rewrite", "Rewrite in active voice: The letter was written by Omar.", "Omar wrote the letter."),
    ChatProbe("count", "How many words are in this phrase? four green glass bottles", "4"),
    ChatProbe("count", "How many times does the letter e appear in cheese?", "3"),
    ChatProbe("definition", "What is the opposite of opaque?", "Transparent."),
    ChatProbe("definition", "Give a synonym for brief.", "Short."),
)


# 24 original 4-choice questions balanced across answer indices 0..3 (6 each).
DEFAULT_MCQ_PROBES: tuple[McqProbe, ...] = (
    McqProbe("q01", "Which instrument measures atmospheric pressure?", ("Barometer", "Thermometer", "Anemometer", "Hygrometer"), 0),
    McqProbe("q02", "Which gas do plants primarily absorb from air for photosynthesis?", ("Oxygen", "Carbon dioxide", "Nitrogen", "Argon"), 1),
    McqProbe("q03", "What is the freezing point of pure water at standard sea-level pressure?", ("100 degrees Celsius", "32 degrees Celsius", "0 degrees Celsius", "-10 degrees Celsius"), 2),
    McqProbe("q04", "Which organ pumps blood throughout the human circulatory system?", ("Lungs", "Liver", "Stomach", "Heart"), 3),
    McqProbe("q05", "Which planet is closest to the Sun?", ("Mercury", "Venus", "Mars", "Jupiter"), 0),
    McqProbe("q06", "What force pulls objects toward the center of Earth?", ("Magnetism", "Gravity", "Friction", "Buoyancy"), 1),
    McqProbe("q07", "Which state of matter has a definite volume but takes the shape of its container?", ("Solid", "Gas", "Liquid", "Plasma"), 2),
    McqProbe("q08", "What part of a plant anchors it in soil and absorbs water?", ("Leaf", "Petal", "Stem", "Root"), 3),
    McqProbe("q09", "Which metal is liquid at room temperature?", ("Mercury", "Iron", "Copper", "Aluminum"), 0),
    McqProbe("q10", "What causes Earth to have day and night?", ("Earth orbiting the Moon", "Earth rotating on its axis", "Clouds blocking sunlight", "Ocean tides shifting"), 1),
    McqProbe("q11", "Which material is a good conductor of electricity?", ("Rubber", "Dry wood", "Copper", "Glass"), 2),
    McqProbe("q12", "How many legs does an adult insect have?", ("Two", "Four", "Eight", "Six"), 3),
    McqProbe("q13", "What type of energy is stored in food?", ("Chemical energy", "Sound energy", "Light energy", "Nuclear energy"), 0),
    McqProbe("q14", "Which process turns liquid water into water vapor at the surface?", ("Freezing", "Evaporation", "Melting", "Deposition"), 1),
    McqProbe("q15", "Which blood vessels carry blood away from the heart?", ("Veins", "Capillaries only", "Arteries", "Valves"), 2),
    McqProbe("q16", "Which natural satellite orbits Earth?", ("Phobos", "Europa", "Titan", "The Moon"), 3),
    McqProbe("q17", "What is the hardest naturally occurring mineral on the Mohs scale?", ("Diamond", "Quartz", "Talc", "Calcite"), 0),
    McqProbe("q18", "Which layer of Earth lies directly beneath the crust?", ("Inner core", "Mantle", "Atmosphere", "Outer core"), 1),
    McqProbe("q19", "What unit is commonly used to measure electric current?", ("Volt", "Ohm", "Ampere", "Watt"), 2),
    McqProbe("q20", "Which vitamin is produced in human skin on exposure to sunlight?", ("Vitamin C", "Vitamin K", "Vitamin B12", "Vitamin D"), 3),
    McqProbe("q21", "What happens to the pitch of a sound when its frequency increases?", ("It becomes higher", "It becomes lower", "It disappears", "It turns into light"), 0),
    McqProbe("q22", "Which simple machine is a ramp?", ("Pulley", "Inclined plane", "Lever", "Wheel and axle"), 1),
    McqProbe("q23", "Which organelle contains genetic material in a eukaryotic cell?", ("Ribosome", "Cell wall", "Nucleus", "Vacuole"), 2),
    McqProbe("q24", "Which ocean is the largest by surface area on Earth?", ("Atlantic Ocean", "Indian Ocean", "Arctic Ocean", "Pacific Ocean"), 3),
)
