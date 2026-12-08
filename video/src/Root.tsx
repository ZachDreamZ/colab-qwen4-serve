import {Composition, staticFile} from 'remotion';
import {QwenVideo} from './Video';
import timings from './timings.json';

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="Qwen4T4"
      component={QwenVideo}
      durationInFrames={Math.ceil(timings.durationSeconds * timings.fps)}
      fps={timings.fps}
      width={1920}
      height={1080}
      defaultProps={{audioSrc: staticFile('narration.m4a')}}
    />
  );
};
