deploy modal containers to all gpu's from an array in config, use these in a new 'benchmark' app that runs small samples of full runs and prints stats 
e.g.: time, batch speed, mem use, prportion of time spent bottlenecked by GPU, by metric calculation, Network, etc
cost (if available) for each run, and if so then a $/Example calculation (perhaps /1000 examples) and display - 
    output table (optional csv storage?) ordered by this metric by default, allow ordering by a particular column via flag
- will need to run over several batch sizes too

benchmark is preferably independent of the modal runtime, will need to discuss on implementation

