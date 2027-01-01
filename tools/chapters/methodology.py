# -*- coding: utf-8 -*-
"""Builds METHODOLOGY.docx. Run from the project root:

    python tools/chapters/methodology.py results/figures METHODOLOGY.docx

This overwrites the file, so do not run it on a chapter that has been edited by hand in Word.
"""
import sys
from chapterlib import Doc, mr, msub, msum, macc

d = Doc()
d.h1('Methodology')
d.p('This chapter explains how TORRS was built and how the three research questions were tested. The study is a '
    'simulation experiment. Every controller was run on the same model of Malta’s road network, with the same '
    'vehicles and the same random seeds, so that differences in the results come from the controllers and not from '
    'the traffic. Section A sets out the design, Sections B and C the road network and the traffic demand, and '
    'Sections D and E the agents and their training. Sections F to H describe the experiment for each research '
    'question, and Section I the measures and statistical tests. Sections J and K cover the limitations, the data '
    'sources and software, and the use of AI tools.')

# ------------------------------------------------------------------------------------------- A
d.h2('A. Research Design')
d.p('The three research questions share one simulation environment and differ in what is varied (Table 1). RQ1 asks '
    'how learned route redistribution compares with rule-based and shortest-path routing. RQ2 compares cloud, fog '
    'and hybrid information architectures under base- and peak-season demand. RQ3 looks for the lowest level of '
    'driver compliance at which congestion falls significantly.')
d.table('**Table 1.** Design of the three experiments.', [9, 32, 27, 15, 17], [
    ['RQ', 'What is varied', 'What stays the same', 'Demand', 'Runs'],
    ['RQ1', 'The controller: TORRS, TORRS without route redistribution, and six baselines',
     'Network, vehicles, seeds', 'Base (1.00) and peak season (1.10)',
     '8 controllers × 2 levels × 10 seeds = 160'],
    ['RQ2', 'What the agents can observe: cloud, fog or hybrid',
     'Learning algorithm, training settings, seeds', 'Six levels, 1.00 to 2.00', '3 × 6 levels × 10 seeds = 180'],
    ['RQ3', 'The share of guided drivers who follow the advice, 0% to 100%, and who gives the advice',
     'The trained RQ1 agents or the fixed-time signals', 'Base (1.00)',
     '(3 × 11 levels + 2 controls) × 30 seeds = 1,050'],
])
d.p('The work ran in five stages: building the road network, generating the traffic, training the agents, running '
    'every controller on traffic it had not been trained on, and testing the differences statistically. Training '
    'and evaluation were kept apart by their random seeds. Training used seeds from 12 to 111, and evaluation used '
    'seeds of 10,000 and above.')

# ------------------------------------------------------------------------------------------- B
d.h2('B. Road Network and Simulator')
d.p('The experiments use SUMO, an open-source simulator that models every vehicle individually [9], in version 1.26. '
    'The road network comes from the OpenStreetMap extract of Malta that Geofabrik published on 4 May 2026. It was '
    'converted with SUMO’s NETCONVERT tool, using the default settings. The result covers Malta and Gozo and '
    'contains 3,255 km of road open to cars, counting each direction separately. Fig. 1 shows the network, the '
    'signals and the four corridors on which TORRS can redistribute traffic.')
d.figure(sys.argv[1] + '/fig_map.png',
         '**Fig. 1.** The simulated road network, with the 186 controlled signals, the four corridors and the six NSO '
         'districts used as fog zones. Road data © OpenStreetMap contributors.',
         'Map of Malta and Gozo showing main roads, 186 signal locations, four numbered corridors and six district names')
d.p('OpenStreetMap records where traffic signals are, but not how they are timed, so NETCONVERT generated the signal '
    'plans [9]. It produced 188 plans, each with a cycle of 90 s. Two have only one phase and cannot be controlled, '
    'which leaves 186 signal agents. Of these, 171 have a single green phase for vehicles: green for about 80 s, '
    'then yellow and red for about 10 s together. Most of them are signalised pedestrian crossings. Only 15 signals '
    'give green to conflicting streams of traffic in turn. This matters when the results are read: at most signals '
    'the decision is when to interrupt the traffic, not how to share green time between roads.')
d.p('Vehicles approaching a signal are counted by 442 lane-area detectors. Each covers at most the first 100 m of its '
    'lane. On 77 lanes, belonging to 47 signals, the lane is longer than that, so the detector ends before the stop '
    'line and the agent cannot see a short queue there.')
d.p('The agents read and control the simulation through SUMO’s TraCI interface [9]. They act every 5 s, and one '
    'episode lasts one simulated hour, or 720 decisions. SUMO normally removes (“teleports”) vehicles that have been '
    'stuck for a long time. This was switched off, so that gridlock stays visible in the results.')

# ------------------------------------------------------------------------------------------- C
d.h2('C. Traffic Demand')
d.p('The traffic demand is synthetic. It was not calibrated against traffic counts or an origin–destination matrix. '
    'The results therefore show how the controllers compare under the same assumed traffic. They do not estimate how '
    'congested Malta’s roads are. The demand has two parts.')
d.p('The first part is the traffic on four corridors, where the route agents act (Table 2). Each corridor offers two '
    'routes that share their first and last road section and nothing in between. The corridors were chosen because '
    'they offer such a choice, not because they are the most congested roads in Malta. Corridors 1, 2 and 4 lie '
    'towards the edges of the islands, and only corridor 3, in Birkirkara, is on a main central road. Flows of 600, '
    '300, 400 and 350 vehicles per hour are multiplied by factors between 0.2 and 1.0 that change every six minutes, '
    'so that traffic builds up to a peak and then falls. This gives about 984 corridor vehicles per run. Every '
    'corridor vehicle starts with route A as its planned route.')
d.table('**Table 2.** The four corridors. Free-flow times assume driving at the speed limit.', [30, 14, 20, 20, 16], [
    ['Corridor', 'Vehicles per run', 'Route A', 'Route B', 'Shared first section'],
    ['1. Birżebbuġa', '361', '808 m, 50 s', '1,055 m, 63 s', '11 m'],
    ['2. Marsaskala', '172', '874 m, 54 s', '468 m, 28 s', '86 m'],
    ['3. Birkirkara', '229', '593 m, 36 s', '440 m, 16 s', '20 m'],
    ['4. Victoria (Gozo)', '222', '520 m, 29 s', '502 m, 31 s', '117 m'],
], align='lrrrr', note='Route A is the slower route in corridors 2 and 3. Section F explains how this is handled.')
d.p('The second part is background traffic across the whole network. SUMO’s randomTrips tool creates one vehicle '
    'every 1.2 s, or 3,000 per hour, between random origins and destinations at least 1 km apart. Together the two '
    'parts put about 3,984 vehicles into each run. This is light traffic for a network of this size, and Section J '
    'returns to it.')
d.p('RQ1 and RQ2 also need a peak-season level. The National Statistics Office (NSO) publishes Malta’s effective population, '
    'which counts tourists as well as residents. In August 2025 it was 671,576, which is 1.06 times the annual '
    'average of 632,011 and 1.13 times the December figure of 594,428 (NSO news release 182/2026). Peak season was '
    'therefore set at 1.10 times base demand, near the middle of these two ratios. This assumes that car traffic '
    'grows in proportion to population, which probably overstates the effect, since many tourists do not drive. The '
    'architectures were also tested at the two ratios themselves (1.06 and 1.13), at a higher bound (1.20), and at '
    'twice the base demand (2.00). The last level is a stress test and does not represent a real season.')

# ------------------------------------------------------------------------------------------- D
d.h2('D. The Agents')
d.p('TORRS has 190 agents: 186 signal agents and four route agents, one for each corridor. Every 5 s, each agent '
    'observes the traffic, chooses an action and receives a reward.')
d.p('*Signal agents.* A signal agent observes the number of vehicles on each of its detectors and their waiting time, '
    'measured as the number of halted vehicles multiplied by 5 s. If it has neighbours, it also observes their '
    'vehicle counts and their latest action probabilities, which Chu et al. call fingerprints [3]. Its action is the '
    'phase of its own signal plan to show for the next 5 s. Yellow and red phases can be chosen too, so most agents '
    'have three actions and none has more than six. When a choice ends a green phase, the signal first shows yellow '
    'for 5 s. The reward of signal *i* penalises queues and long waits:')
L = lambda a, b: msub(mr(a), mr(b))
d.eq(L('r', 'i') + mr(' = −') + msum(mr('l∈') + L('L', 'i'),
     mr('( 5 ') + mr('min', plain=True) + mr('(40, ') + L('h', 'l') + mr(') + ') + L('w', 'l') + mr(' )')), 1)
d.p('where *L~i~* is the set of lanes leading to the signal, *h~l~* is the number of halted vehicles on lane *l*, and '
    '*w~l~* is the time in seconds that the vehicle nearest the stop line has been waiting.'
    .replace('*L~i~*', '*L*~i~').replace('*h~l~*', '*h*~l~').replace('*w~l~*', '*w*~l~'))
d.p('*Route agents.* A route agent observes how many of its corridor’s vehicles are on the shared first section, and '
    'how many vehicles are on the sections of both routes, with nearer sections given more weight. Its action is route '
    'A or route B. Every corridor vehicle that is on the first section at that moment, and that follows the advice, '
    'is given that route. After it has left the first section its route no longer changes. A driver can therefore be '
    'advised only while on the first section, and where that section is short some drivers pass it between two '
    'decisions and are never advised. Over the 30 seeds of RQ3, the agents reached every vehicle in corridors 2 and '
    '4, but on average only 42% in corridor 1 and 46% in corridor 3, or 66% of corridor vehicles overall. The reward is 1,000 times the number of the corridor’s vehicles on the final '
    'section, so the agent is rewarded for traffic that gets through, not directly for travel time.')

# ------------------------------------------------------------------------------------------- E
d.h2('E. Learning Algorithm and Training')
d.p('The agents learn with MA2C, the multi-agent advantage actor-critic algorithm of Chu et al. [3] described in '
    'Section F of the Literature Review. Each agent has two neural networks of its own: an actor, which gives the '
    'probability of each action, and a critic, which estimates the future reward. In both, each type of input passes '
    'through its own fully connected layer, and the results are combined in an LSTM layer of 128 units that lets the '
    'agent take recent traffic into account. After every 144 decisions, or 12 simulated minutes, both networks are '
    'updated using the gap between the reward received and the critic’s estimate. An entropy bonus encourages the '
    'agent to keep trying different actions, and is reduced during training. The program was adapted from an existing '
    'implementation for the Sioux Falls test network [[(author to add the name and link of the original code)]].')
d.p('As in MA2C, each agent is trained on its own reward plus a share of its neighbours’ rewards:')
d.eq(msub(macc(mr('r')), mr('i')) + mr(' = ') + L('r', 'i') + mr(' + γ ') + msum(mr('j∈') + L('N', 'i'), L('r', 'j')), 2)
d.p('where *N*~i~ is the set of neighbours of agent *i* and γ is 0.3 between signals. The result is scaled and limited '
    'to the range −6 to 6. Unlike in the original algorithm, the neighbours’ observations are not scaled down.')
d.p('For RQ1, two signals are neighbours only if a single road section joins them directly. OpenStreetMap divides '
    'roads into many short sections, so this rule finds few pairs: 146 of the 186 signals have no neighbour, 39 have '
    'one and one has two. The route agents exchange no information with the signals. The RQ1 controller therefore '
    'behaves largely as a set of independent actor-critic agents, which affect one another through the traffic more '
    'than by sharing information. The wider neighbourhoods of RQ2 test what sharing adds.')
d.table('**Table 3.** Training settings.', [34, 21, 27, 18], [
    ['Setting', 'Value', 'Setting', 'Value'],
    ['Training length', '100 episodes', 'Optimiser', 'Adam'],
    ['Decisions in total', '72,000', 'Learning rate', '2.5 × 10^−4^ to 10^−6^, linear'],
    ['Updates per agent', '500', 'Entropy weight, signals', '0.05, decreasing'],
    ['Decisions per update', '144', 'Entropy weight, routes', '0.01, decreasing'],
    ['Discount factor', '0.99', 'Gradient norm limit', '30'],
    ['Reward scale, signals / routes', '400 / 100', 'LSTM units', '128'],
])
d.p('Each training episode used a new random seed, and so new background traffic. The RQ1 training was interrupted '
    'and resumed several times. Each time, the seeds started again from 12 and the optimiser lost its internal state, '
    'so some traffic was seen more than once. For RQ2 the program was changed so that both carry on after an '
    'interruption. The model saved after the last episode was used for the evaluation, whatever its results. During '
    'evaluation the agents no longer learn, but they still sample their actions from the learned probabilities.')

# ------------------------------------------------------------------------------------------- F
d.h2('F. RQ1: Comparing Controllers')
d.p('RQ1 compares TORRS with the controllers in Table 4 at base demand and at peak-season demand. The rerouting baselines use SUMO’s built-in '
    'rerouting. Every 60 s, each vehicle compares its route with current travel times and changes to the fastest one. '
    'This is the rule-based shortest-path strategy that Pan et al. call Dynamic Shortest Path [15].')
d.table('**Table 4.** Controllers compared in RQ1.', [28, 30, 42], [
    ['Controller', 'Signals', 'Routes'],
    ['TORRS (MA2C)', 'Learned', 'Learned, corridor vehicles only'],
    ['TORRS, routing off', 'Learned (same trained agents)', 'All corridor vehicles stay on route A'],
    ['Fixed-time', 'Fixed 90 s plans', 'All corridor vehicles stay on route A'],
    ['Fixed-time, faster route', 'Fixed 90 s plans', 'Corridor vehicles start on the route that is faster in free flow'],
    ['Actuated', 'Actuated', 'All corridor vehicles stay on route A'],
    ['Fixed-time + rerouting', 'Fixed 90 s plans', 'SUMO rerouting, all vehicles'],
    ['Actuated + rerouting', 'Actuated', 'SUMO rerouting, all vehicles'],
    ['Greedy', 'Phase with the highest count', 'All corridor vehicles stay on route A'],
])
d.p('Three points affect how the comparison is read. First, SUMO rerouting moves every vehicle, while TORRS can only '
    'advise the corridor vehicles, about a quarter of the traffic. The rerouting baselines therefore reach far more '
    'drivers, and RQ3 adds a version limited to the corridor vehicles. Second, route A is the slower route in '
    'corridors 2 and 3, so a method that moves drivers away from it could gain simply by doing so. The “faster route” baseline '
    'shows how much a fixed, sensible choice of route already gives. It was added after the first RQ1 '
    'results were known, when this property of the corridors was noticed. Third, the greedy controller was '
    'inherited from the Sioux Falls program and links phases to approaches in a way that does not fit Malta’s '
    'junctions. Its results are reported for completeness, but beating it is not treated as evidence for TORRS.')
d.p('Turning the route agents off, while keeping the same trained signal agents and seeds, isolates what route '
    'redistribution adds to signal control.')
d.p('The peak-season runs were made last, after all other results were known. They use '
    'the same controllers, seeds and tests as the base-demand runs, and the analysis was fixed before the first of them '
    'was started. TORRS was trained at base demand only, so these runs also show how it copes with traffic '
    'somewhat heavier than it was trained on.')

# ------------------------------------------------------------------------------------------- G
d.h2('G. RQ2: Cloud, Fog and Hybrid Architectures')
d.p('RQ2 changes what the agents can observe and keeps everything else the same (Table 5). In the cloud design every '
    'agent receives the data of all the others. In the fog design it receives only data from its own district, using '
    'the six statistical districts of the NSO. The hybrid design adds to the fog design a short summary of the whole '
    'network: the average queue and the average waiting time in each district. Because an agent can now have up to 185 '
    'neighbours, equation (2) uses the average of their rewards instead of the sum. The route agents now observe '
    'signals as well, and each adds 0.1 times the average reward of those signals to its own.')
d.table('**Table 5.** The three information architectures.', [42, 19, 19, 20], [
    ['', 'Cloud', 'Fog', 'Hybrid'],
    ['Signals that a signal agent observes', '185', '11 to 55, by district', '11 to 55, by district'],
    ['Summary of the six districts', 'No', 'No', 'Yes, 12 values'],
    ['Input values, all agents together', '146,913', '30,008', '32,288'],
    ['Trainable parameters', '68.2 million', '43.9 million', '44.1 million'],
    ['Size of the saved model', '781 MB', '502 MB', '505 MB'],
], align='lrrr')
d.p('Each architecture was trained once, for 100 episodes with training seeds 12 to 111, and then tested at the six '
    'demand levels of Section C. Three properties are compared. *Performance* uses the measures in Section I. '
    '*Scalability* is judged by the number of inputs and parameters. Training time is not compared, because the '
    'computer was sometimes used for other work. *Stability* is judged by how much the waiting time varies between '
    'training episodes. The experiment compares the information the agents have. It does not model communication '
    'delay, bandwidth or lost messages, which are the main practical arguments for fog computing [11].')

# ------------------------------------------------------------------------------------------- H
d.h2('H. RQ3: Driver Compliance')
d.p('In RQ3, compliance is the share of guided drivers who follow the advice they are given. In the first '
    'two arms below, these are the corridor vehicles, about 25% of the traffic, so full compliance there does not mean '
    'that every vehicle is guided. '
    'In the TORRS runs the share is lower still, about 16%, because the route agents reach only two-thirds of the '
    'corridor vehicles (Section D). '
    'Whether a driver complies is decided once, by a fixed random number between 0 and 1 for each vehicle and seed. '
    'The driver complies if the number is below the compliance level. A driver who complies at 30% therefore also '
    'complies at every higher level, and the same drivers comply in every arm. Drivers who do not comply keep their '
    'original route.')
d.p('Compliance was raised from 0% to 100% in steps of 10% in three arms. In the first, TORRS advises the drivers. In '
    'the second, SUMO rerouting guides the same corridor drivers under fixed-time signals, which is the closest '
    'rule-based equivalent. In the third, SUMO rerouting guides every driver, corridor and background. Two controls were added at a '
    'single level: the faster-route baseline of RQ1, and TORRS with the route agents replaced by a coin flip, which '
    'tests whether the learned advice is better than an even split. The agents were not retrained. All TORRS runs '
    'use the agents from RQ1, which were trained with every driver complying.')
d.p('RQ3 uses 30 seeds: the ten from RQ1 and 20 new ones. Ten seeds could only just detect the '
    'effect of full compliance in RQ1 at base demand (13.5 s), so they would not be enough to find smaller effects at lower levels. The rule for the answer '
    'was fixed before the sweep was run, although the RQ1 results already showed the first ten seeds at 0% and 100% in '
    'two of the arms. The minimum compliance is the lowest level at which mean travel time is significantly lower than at 0% '
    'in the corrected t-test and stays significantly lower at every higher level. The Wilcoxon test is reported next to '
    'it as a check. If no level meets this rule, the thesis reports that no '
    'minimum was found. A second reading, also fixed in advance, tests the levels from 100% downwards without '
    'correction and stops at the first one that is not significant.')

# ------------------------------------------------------------------------------------------- I
d.h2('I. Measures and Statistical Tests')
d.p('Table 6 lists the measures. Mean travel time is the main one. Vehicles that are still driving when the hour ends '
    'are included, with the time they have spent so far. Leaving them out would favour a controller that lets some '
    'vehicles get stuck. Vehicles that a queue keeps from entering the network are not included. This affected '
    'the greedy controller in RQ1 and some RQ3 runs. For RQ3 and the peak-season runs of RQ1, a check '
    'was therefore added that measures the time from each vehicle’s planned departure.')
d.table('**Table 6.** Measures, calculated for each run.', [31, 69], [
    ['Measure', 'Definition'],
    ['Travel time (s)', 'Mean time in the network over all vehicles that entered, finished or not'],
    ['Waiting time (s)', 'Mean time spent halted over all vehicles that entered'],
    ['Completed trips (%)', 'Vehicles that reached their destination within the hour'],
    ['Total delay (veh-h)', 'Vehicle-hours lost compared with driving at free-flow speed'],
    ['Network speed (km/h)', 'Mean speed of all vehicles on the road'],
    ['Congestion duration (min)', 'Minutes in which more than 10% of the vehicles on the road are halted'],
    ['Congested road (km)', 'Length of road where the average speed is below half the speed limit'],
    ['Traffic on minor roads (%)', 'Vehicle-kilometres on residential, living-street and service roads'],
    ['Route imbalance', 'Mean over the four corridors of |share on route B − 0.5|; 0 is an even split'],
])
d.p('Traffic varies strongly from one seed to the next, so all comparisons are paired: two controllers are compared on '
    'the same seed, and the test is applied to the differences. Following the advice of Henderson et al. to use '
    'several seeds and proper significance tests [25], each comparison reports the mean difference, its 95% '
    'confidence interval, a paired t-test and a Wilcoxon signed-rank test, which does not assume that the differences '
    'are normally distributed. A single run with severe congestion can make the two tests disagree. Where that '
    'happens, both results are given and no firm conclusion is drawn.')
d.p('Testing many comparisons raises the chance of a false positive, so p-values are corrected with Holm’s method. For '
    'each measure, the correction covers all six baselines at one demand level in RQ1, all three pairs of architectures at all six demand '
    'levels in RQ2, and all ten compliance levels within an arm in RQ3. The routing-off comparison in RQ1 and the single '
    'comparisons between arms in RQ3 each answer a question of their own and are not corrected. A difference is called significant when the corrected p-value is below 0.05.')

# ------------------------------------------------------------------------------------------- J
d.h2('J. Limitations and Changes from the Proposal')
d.p('Six limitations apply to all the results. (1) The demand is synthetic and light, so the results show relative '
    'effects under assumed traffic. (2) The signal plans were generated by NETCONVERT and are not the plans used on '
    'Malta’s roads. (3) Pedestrians are not simulated. A learned signal has no minimum green or red time and no duty '
    'to serve a crossing, so its behaviour could not be used on the street without further rules. (4) Some detectors '
    'do not reach the stop line. (5) Every learned controller was trained once. The seeds measure how much the '
    'results vary with the traffic, but not how much they would vary if the agents were trained again, which can be '
    'considerable [25]. (6) Drivers comply at random. Real drivers are more likely to refuse long detours [21].')
d.p('Some plans in the proposal were changed. The agents were built in TensorFlow and not in PyTorch, because the '
    'program they were adapted from uses TensorFlow. The demand was not calibrated with NSO or origin–destination '
    'data, and the network was not validated against GeoHub or other official map data. The deep-learning baseline '
    'GAQ-EBkSP [10] and the incident scenarios were not implemented. TORRS is therefore compared with rule-based and '
    'shortest-path methods, but not with another learned rerouting method.')

# ------------------------------------------------------------------------------------------- K
d.h2('K. Data, Software and Use of AI Tools')
d.p('The road network is derived from OpenStreetMap data, © OpenStreetMap contributors, available under the Open '
    'Database License (ODbL) 1.0. The extract was downloaded from Geofabrik. The districts and the population figures '
    'come from the NSO. The study uses no personal data and involved no participants. The simulations ran in SUMO 1.26 '
    'on a desktop computer (AMD Ryzen 7 7700X, 32 GB of memory). The agents were built with Python 3.11 and '
    'TensorFlow 2.18, and the statistical tests use SciPy.')
d.p('An AI assistant, Claude Code by Anthropic, was used in this project to write and test program code, to choose the '
    'corridors and background traffic, to run the experiments and the analysis, and to draft text, including this '
    'chapter. All results were produced by SUMO simulations and can be recalculated from the saved output. [[(Author '
    'to check this statement, add their own part in the work, and match it to MCAST’s AI declaration form.)]]')

out = sys.argv[2]
d.save(out, 'Methodology')
print(out, 'body words', d.words)
