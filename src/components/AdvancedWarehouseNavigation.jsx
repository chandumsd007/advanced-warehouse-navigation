import React, { useEffect, useRef, useState } from 'react';
import { Play, Pause, RotateCcw, Package, Brain, Zap } from 'lucide-react';

const AdvancedWarehouseNavigation = () => {
  const canvasRef = useRef(null);
  const [isRunning, setIsRunning] = useState(true);
  const [selectedAlgorithm, setSelectedAlgorithm] = useState('q_learning');
  const [showSensors, setShowSensors] = useState(false);
  const robotsRef = useRef([]);
  const obstaclesRef = useRef([]);
  const targetsRef = useRef([]);
  const landmarksRef = useRef([]);
  const qTableRef = useRef({});
  const pheromoneGridRef = useRef([]);
  const animationRef = useRef(null);
  const statsRef = useRef({ 
    delivered: 0, 
    collisions: 0, 
    totalDistance: 0,
    learningRate: 0.1,
    explorationRate: 0.3,
    episodes: 0
  });

  const GRID_SIZE = 20;

  class Robot {
    constructor(x, y, id) {
      this.position = { x, y };
      this.velocity = { x: 0, y: 0 };
      this.target = null;
      this.id = id;
      this.path = [];
      this.hasPackage = false;
      this.speed = 2;
      this.sensorRange = 100;
      this.pathIndex = 0;
      this.color = `hsl(${(id * 60) % 360}, 70%, 60%)`;
      this.memory = []; // Path memory
      this.uncertaintyLevel = 0; // 0 = confident, 1 = lost
      this.distanceFromLastLandmark = 0;
      this.visitedStates = new Set();
      this.experienceBuffer = [];
      this.stuck = 0;
      this.lastPosition = { x, y };
    }

    findNearestTarget(targets) {
      let nearest = null;
      let minDist = Infinity;
      
      for (let target of targets) {
        if (!target.claimed) {
          let d = this.distance(this.position, target);
          if (d < minDist) {
            minDist = d;
            nearest = target;
          }
        }
      }
      
      if (nearest) {
        nearest.claimed = true;
        this.target = nearest;
        this.hasPackage = false;
        this.memory = [];
        this.uncertaintyLevel = 0;
      }
    }

    detectLandmarks(landmarks) {
      let nearestLandmark = null;
      let minDist = Infinity;
      
      for (let landmark of landmarks) {
        const d = this.distance(this.position, landmark);
        if (d < 60) {
          if (d < minDist) {
            minDist = d;
            nearestLandmark = landmark;
          }
        }
      }
      
      if (nearestLandmark) {
        this.distanceFromLastLandmark = 0;
        this.uncertaintyLevel = Math.max(0, this.uncertaintyLevel - 0.1);
      } else {
        this.distanceFromLastLandmark += this.speed;
        if (this.distanceFromLastLandmark > 150) {
          this.uncertaintyLevel = Math.min(1, this.uncertaintyLevel + 0.01);
        }
      }
    }

    getState() {
      const gridX = Math.floor(this.position.x / GRID_SIZE);
      const gridY = Math.floor(this.position.y / GRID_SIZE);
      const hasTarget = this.target ? 1 : 0;
      const hasPkg = this.hasPackage ? 1 : 0;
      return `${gridX},${gridY},${hasTarget},${hasPkg}`;
    }

    qLearningAction(qTable, obstacles, width, height, stats) {
      const state = this.getState();
      const actions = ['up', 'down', 'left', 'right', 'stay'];
      
      if (!qTable[state]) {
        qTable[state] = {};
        actions.forEach(a => qTable[state][a] = Math.random() * 0.1);
      }
      
      let action;
      if (Math.random() < stats.explorationRate) {
        action = actions[Math.floor(Math.random() * actions.length)];
      } else {
        action = Object.keys(qTable[state]).reduce((a, b) => 
          qTable[state][a] > qTable[state][b] ? a : b
        );
      }
      
      const oldPos = { ...this.position };
      this.executeAction(action);
      
      const collided = this.checkCollision(obstacles);
      const atTarget = this.target && this.distance(this.position, this.target) < 15;
      
      let reward = -0.1;
      if (collided) {
        reward = -10;
        this.position = oldPos;
        stats.collisions++;
      } else if (atTarget) {
        reward = 100;
      } else if (this.target) {
        const oldDist = this.distance(oldPos, this.target);
        const newDist = this.distance(this.position, this.target);
        reward += (oldDist - newDist) * 0.5;
      }
      
      const newState = this.getState();
      if (!qTable[newState]) {
        qTable[newState] = {};
        actions.forEach(a => qTable[newState][a] = 0);
      }
      
      const maxQNext = Math.max(...Object.values(qTable[newState]));
      qTable[state][action] = qTable[state][action] + 
        stats.learningRate * (reward + 0.9 * maxQNext - qTable[state][action]);
      
      this.experienceBuffer.push({ state, action, reward, newState });
      if (this.experienceBuffer.length > 50) {
        this.experienceBuffer.shift();
      }
    }

    executeAction(action) {
      const moveSpeed = this.speed;
      switch(action) {
        case 'up': this.position.y -= moveSpeed; break;
        case 'down': this.position.y += moveSpeed; break;
        case 'left': this.position.x -= moveSpeed; break;
        case 'right': this.position.x += moveSpeed; break;
      }
    }

    memoryBasedNavigation(obstacles, landmarks) {
      if (!this.target) return;
      
      this.memory.push({ ...this.position });
      if (this.memory.length > 100) {
        this.memory.shift();
      }
      
      this.detectLandmarks(landmarks);
      
      const dx = this.target.x - this.position.x;
      const dy = this.target.y - this.position.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      
      let desiredVel = {
        x: (dx / dist) * this.speed,
        y: (dy / dist) * this.speed
      };
      
      if (this.uncertaintyLevel > 0.5) {
        const randomWander = {
          x: (Math.random() - 0.5) * this.uncertaintyLevel * 2,
          y: (Math.random() - 0.5) * this.uncertaintyLevel * 2
        };
        desiredVel.x += randomWander.x;
        desiredVel.y += randomWander.y;
      }
      
      const avoidance = this.avoidObstacles(obstacles);
      
      this.velocity.x = desiredVel.x * 0.6 + avoidance.x * 0.4;
      this.velocity.y = desiredVel.y * 0.6 + avoidance.y * 0.4;
      
      const mag = Math.sqrt(this.velocity.x ** 2 + this.velocity.y ** 2);
      if (mag > this.speed) {
        this.velocity.x = (this.velocity.x / mag) * this.speed;
        this.velocity.y = (this.velocity.y / mag) * this.speed;
      }
      
      this.position.x += this.velocity.x;
      this.position.y += this.velocity.y;
    }

    adaptivePSO(robots, obstacles, landmarks, pheromones) {
      if (!this.target) return;
      
      this.detectLandmarks(landmarks);
      
      const cognitive = {
        x: this.target.x - this.position.x,
        y: this.target.y - this.position.y
      };
      
      const social = { x: 0, y: 0 };
      let nearbyCount = 0;
      for (let other of robots) {
        if (other !== this && other.target) {
          const d = this.distance(this.position, other.position);
          if (d < 80) {
            social.x += other.velocity.x;
            social.y += other.velocity.y;
            nearbyCount++;
          }
        }
      }
      if (nearbyCount > 0) {
        social.x /= nearbyCount;
        social.y /= nearbyCount;
      }
      
      const gridX = Math.floor(this.position.x / GRID_SIZE);
      const gridY = Math.floor(this.position.y / GRID_SIZE);
      const pheromoneInfluence = { x: 0, y: 0 };
      
      for (let dx = -2; dx <= 2; dx++) {
        for (let dy = -2; dy <= 2; dy++) {
          const nx = gridX + dx;
          const ny = gridY + dy;
          if (pheromones[ny]?.[nx]) {
            const strength = pheromones[ny][nx];
            pheromoneInfluence.x += dx * strength;
            pheromoneInfluence.y += dy * strength;
          }
        }
      }
      
      const avoidance = this.avoidObstacles(obstacles);
      
      const cogWeight = 0.4 - this.uncertaintyLevel * 0.2;
      const socWeight = 0.2 + this.uncertaintyLevel * 0.15;
      const pheroWeight = 0.15;
      const avoidWeight = 0.25;
      
      this.velocity.x = cogWeight * cognitive.x + 
                        socWeight * social.x + 
                        pheroWeight * pheromoneInfluence.x +
                        avoidWeight * avoidance.x;
      this.velocity.y = cogWeight * cognitive.y + 
                        socWeight * social.y + 
                        pheroWeight * pheromoneInfluence.y +
                        avoidWeight * avoidance.y;
      
      const mag = Math.sqrt(this.velocity.x ** 2 + this.velocity.y ** 2);
      if (mag > this.speed) {
        this.velocity.x = (this.velocity.x / mag) * this.speed;
        this.velocity.y = (this.velocity.y / mag) * this.speed;
      }
      
      this.position.x += this.velocity.x;
      this.position.y += this.velocity.y;
      
      if (pheromones[gridY]?.[gridX] !== undefined) {
        pheromones[gridY][gridX] = Math.min(1, pheromones[gridY][gridX] + 0.05);
      }
    }

    avoidObstacles(obstacles) {
      const avoidance = { x: 0, y: 0 };
      
      for (let obs of obstacles) {
        const closestX = Math.max(obs.x, Math.min(this.position.x, obs.x + obs.width));
        const closestY = Math.max(obs.y, Math.min(this.position.y, obs.y + obs.height));
        const dist = this.distance(this.position, { x: closestX, y: closestY });
        
        if (dist < this.sensorRange) {
          const force = (this.sensorRange - dist) / this.sensorRange;
          avoidance.x += (this.position.x - closestX) * force * 2;
          avoidance.y += (this.position.y - closestY) * force * 2;
        }
      }
      
      return avoidance;
    }

    checkCollision(obstacles) {
      for (let obs of obstacles) {
        if (this.position.x > obs.x - 10 && 
            this.position.x < obs.x + obs.width + 10 &&
            this.position.y > obs.y - 10 && 
            this.position.y < obs.y + obs.height + 10) {
          return true;
        }
      }
      return false;
    }

    update(algorithm, robots, obstacles, landmarks, pheromones, qTable, width, height, stats) {
      if (!this.target) return;
      
      const movedDist = this.distance(this.position, this.lastPosition);
      if (movedDist < 0.5) {
        this.stuck++;
      } else {
        this.stuck = 0;
      }
      
      if (this.stuck > 30) {
        this.position.x += (Math.random() - 0.5) * 20;
        this.position.y += (Math.random() - 0.5) * 20;
        this.stuck = 0;
      }
      
      this.lastPosition = { ...this.position };
      
      if (algorithm === 'q_learning') {
        this.qLearningAction(qTable, obstacles, width, height, stats);
      } else if (algorithm === 'memory_based') {
        this.memoryBasedNavigation(obstacles, landmarks);
      } else if (algorithm === 'adaptive_pso') {
        this.adaptivePSO(robots, obstacles, landmarks, pheromones);
      }
      
      this.position.x = Math.max(10, Math.min(width - 10, this.position.x));
      this.position.y = Math.max(10, Math.min(height - 10, this.position.y));
      
      const dist = this.distance(this.position, this.target);
      if (dist < 15) {
        if (!this.hasPackage) {
          this.hasPackage = true;
          this.target = { x: 50, y: 50 };
          this.uncertaintyLevel = 0;
        } else {
          stats.delivered++;
          stats.totalDistance += this.memory.length * 2;
          this.target = null;
          this.path = [];
          this.memory = [];
          this.uncertaintyLevel = 0;
          stats.episodes++;
        }
      }
    }

    distance(a, b) {
      return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
    }

    draw(ctx, showSensors) {
      if (showSensors) {
        ctx.strokeStyle = `${this.color}30`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(this.position.x, this.position.y, this.sensorRange, 0, Math.PI * 2);
        ctx.stroke();
        
        if (this.memory.length > 1) {
          ctx.strokeStyle = `${this.color}20`;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(this.memory[0].x, this.memory[0].y);
          for (let i = 1; i < this.memory.length; i++) {
            ctx.lineTo(this.memory[i].x, this.memory[i].y);
          }
          ctx.stroke();
        }
      }
      
      const size = 8 + this.uncertaintyLevel * 4;
      ctx.fillStyle = this.color;
      ctx.strokeStyle = this.hasPackage ? '#fbbf24' : '#1e293b';
      ctx.lineWidth = 2;
      
      ctx.beginPath();
      ctx.arc(this.position.x, this.position.y, size, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      
      if (this.uncertaintyLevel > 0.3) {
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(this.position.x, this.position.y, size + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  const initSimulation = (width, height) => {
    const robots = [];
    for (let i = 0; i < 4; i++) {
      robots.push(new Robot(50, 50 + i * 25, i));
    }
    
    const obstacles = [
      { x: 200, y: 150, width: 100, height: 20 },
      { x: 400, y: 100, width: 20, height: 150 },
      { x: 150, y: 350, width: 150, height: 20 },
      { x: 500, y: 300, width: 80, height: 20 },
      { x: 300, y: 450, width: 20, height: 100 },
      { x: 600, y: 200, width: 20, height: 100 }
    ];
    
    const targets = [];
    for (let i = 0; i < 10; i++) {
      targets.push({
        x: 150 + Math.random() * 500,
        y: 150 + Math.random() * 400,
        claimed: false
      });
    }
    
    const landmarks = [
      { x: 100, y: 100, type: 'visual' },
      { x: 350, y: 200, type: 'visual' },
      { x: 600, y: 400, type: 'visual' },
      { x: 250, y: 500, type: 'visual' },
      { x: 700, y: 150, type: 'visual' }
    ];
    
    const pheromones = [];
    for (let y = 0; y < Math.ceil(height / GRID_SIZE); y++) {
      pheromones[y] = [];
      for (let x = 0; x < Math.ceil(width / GRID_SIZE); x++) {
        pheromones[y][x] = 0;
      }
    }
    
    return { robots, obstacles, targets, landmarks, pheromones };
  };

  const animate = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    
    ctx.fillStyle = '#f1f5f9';
    ctx.fillRect(0, 0, width, height);
    
    if (selectedAlgorithm === 'adaptive_pso') {
      const pheromones = pheromoneGridRef.current;
      for (let y = 0; y < pheromones.length; y++) {
        for (let x = 0; x < pheromones[y].length; x++) {
          if (pheromones[y][x] > 0) {
            ctx.fillStyle = `rgba(59, 130, 246, ${pheromones[y][x] * 0.3})`;
            ctx.fillRect(x * GRID_SIZE, y * GRID_SIZE, GRID_SIZE, GRID_SIZE);
            pheromones[y][x] *= 0.99;
          }
        }
      }
    }
    
    ctx.fillStyle = '#10b981';
    ctx.fillRect(30, 30, 40, 40);
    ctx.fillStyle = '#fff';
    ctx.font = '12px monospace';
    ctx.fillText('HOME', 35, 55);
    
    for (let landmark of landmarksRef.current) {
      ctx.fillStyle = '#8b5cf6';
      ctx.beginPath();
      ctx.arc(landmark.x, landmark.y, 12, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.font = '10px monospace';
      ctx.fillText('L', landmark.x - 4, landmark.y + 4);
    }
    
    for (let obs of obstaclesRef.current) {
      ctx.fillStyle = '#475569';
      ctx.fillRect(obs.x, obs.y, obs.width, obs.height);
    }
    
    for (let target of targetsRef.current) {
      if (!target.claimed) {
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath();
        ctx.arc(target.x, target.y, 8, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    
    for (let robot of robotsRef.current) {
      if (!robot.target) {
        robot.findNearestTarget(targetsRef.current);
      }
      robot.update(
        selectedAlgorithm,
        robotsRef.current,
        obstaclesRef.current,
        landmarksRef.current,
        pheromoneGridRef.current,
        qTableRef.current,
        width,
        height,
        statsRef.current
      );
      robot.draw(ctx, showSensors);
    }
    
    if (isRunning) {
      animationRef.current = requestAnimationFrame(animate);
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    canvas.width = 800;
    canvas.height = 600;
    
    const { robots, obstacles, targets, landmarks, pheromones } = initSimulation(
      canvas.width,
      canvas.height
    );
    
    robotsRef.current = robots;
    obstaclesRef.current = obstacles;
    targetsRef.current = targets;
    landmarksRef.current = landmarks;
    pheromoneGridRef.current = pheromones;
    qTableRef.current = {};
    statsRef.current = { 
      delivered: 0, 
      collisions: 0, 
      totalDistance: 0,
      learningRate: 0.1,
      explorationRate: 0.3,
      episodes: 0
    };
    
    if (isRunning) {
      animate();
    }
    
    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [isRunning, selectedAlgorithm]);

  const handleReset = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const { robots, obstacles, targets, landmarks, pheromones } = initSimulation(
      canvas.width,
      canvas.height
    );
    
    robotsRef.current = robots;
    obstaclesRef.current = obstacles;
    targetsRef.current = targets;
    landmarksRef.current = landmarks;
    pheromoneGridRef.current = pheromones;
    qTableRef.current = {};
    statsRef.current = { 
      delivered: 0, 
      collisions: 0, 
      totalDistance: 0,
      learningRate: 0.1,
      explorationRate: 0.3,
      episodes: 0
    };
  };

  return (
    <div className="w-full min-h-screen bg-slate-900 p-6">
      <div className="max-w-6xl mx-auto">
        <div className="bg-slate-800 rounded-lg p-6 mb-6 shadow-xl">
          <div className="flex items-center gap-3 mb-4">
            <Brain className="text-purple-400" size={32} />
            <div>
              <h1 className="text-3xl font-bold text-white">
                Advanced Bio-Inspired Navigation
              </h1>
              <p className="text-slate-400 text-sm">With Learning, Memory & Uncertainty</p>
            </div>
          </div>
          
          <div className="flex flex-wrap gap-4 items-center mb-4">
            <button
              onClick={() => setIsRunning(!isRunning)}
              className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg transition"
            >
              {isRunning ? <Pause size={20} /> : <Play size={20} />}
              {isRunning ? 'Pause' : 'Play'}
            </button>
            
            <button
              onClick={handleReset}
              className="flex items-center gap-2 px-4 py-2 bg-slate-600 hover:bg-slate-700 text-white rounded-lg transition"
            >
              <RotateCcw size={20} />
              Reset
            </button>
            
            <select
              value={selectedAlgorithm}
              onChange={(e) => setSelectedAlgorithm(e.target.value)}
              className="px-4 py-2 bg-slate-700 text-white rounded-lg border border-slate-600"
            >
              <option value="q_learning">Q-Learning (RL)</option>
              <option value="memory_based">Memory-Based Navigation</option>
              <option value="adaptive_pso">Adaptive PSO + Pheromones</option>
            </select>
            
            <button
              onClick={() => setShowSensors(!showSensors)}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg transition ${
                showSensors 
                  ? 'bg-purple-600 hover:bg-purple-700 text-white' 
                  : 'bg-slate-700 hover:bg-slate-600 text-slate-300'
              }`}
            >
              <Zap size={20} />
              Sensors
            </button>
          </div>
          
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-center mb-4">
            <div className="bg-slate-700 rounded p-3">
              <div className="text-2xl font-bold text-green-400">
                {statsRef.current.delivered}
              </div>
              <div className="text-xs text-slate-300">Delivered</div>
            </div>
            <div className="bg-slate-700 rounded p-3">
              <div className="text-2xl font-bold text-red-400">
                {statsRef.current.collisions}
              </div>
              <div className="text-xs text-slate-300">Collisions</div>
            </div>
            <div className="bg-slate-700 rounded p-3">
              <div className="text-2xl font-bold text-purple-400">
                {Object.keys(qTableRef.current).length}
              </div>
              <div className="text-xs text-slate-300">States Learned</div>
            </div>
            <div className="bg-slate-700 rounded p-3">
              <div className="text-2xl font-bold text-blue-400">
                {statsRef.current.episodes}
              </div>
              <div className="text-xs text-slate-300">Episodes</div>
            </div>
          </div>
          
          <div className="p-4 bg-slate-700 rounded text-sm text-slate-200">
            <p className="font-semibold mb-2">🐱 Cat-Inspired Features:</p>
            {selectedAlgorithm === 'q_learning' && (
              <div>
                <p><strong>Q-Learning (Reinforcement Learning):</strong> Robots learn from experience, building a value table of state-action pairs. Like your cat learning which routes are safe!</p>
                <p className="mt-1 text-xs">• Exploration vs Exploitation • Reward-based learning • Collision penalties</p>
              </div>
            )}
            {selectedAlgorithm === 'memory_based' && (
              <div>
                <p><strong>Memory-Based Navigation:</strong> Robots remember their path (blue trails) and use landmarks (purple L markers) to reduce uncertainty. When far from landmarks, they become "lost" (red ring) and wander more.</p>
                <p className="mt-1 text-xs">• Spatial memory • Landmark recognition • Uncertainty modeling</p>
              </div>
            )}
            {selectedAlgorithm === 'adaptive_pso' && (
              <div>
                <p><strong>Adaptive PSO + Pheromones:</strong> Combines swarm intelligence with scent trails. Behavior adapts based on uncertainty - more lost = more social following.</p>
                <p className="mt-1 text-xs">• Digital scent trails • Adaptive weighting • Multi-modal sensing</p>
              </div>
            )}
          </div>
          
          <div className="mt-3 p-3 bg-blue-900/30 border border-blue-500/50 rounded text-xs text-blue-200">
            <p><strong>Legend:</strong> 🟣 Landmarks (like visual markers) • 🟡 Packages • 🟢 Home Base • Red Ring = High Uncertainty (lost!)</p>
          </div>
        </div>
        
        <div className="bg-slate-800 rounded-lg p-4 shadow-xl">
          <canvas
            ref={canvasRef}
            className="w-full border-2 border-slate-700 rounded"
            style={{ maxWidth: '800px', margin: '0 auto', display: 'block' }}
          />
        </div>
      </div>
    </div>
  );
};

export default AdvancedWarehouseNavigation;